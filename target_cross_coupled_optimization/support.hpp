/*
 * ESE 224 - Support: data structures and databases
 */
#ifndef SUPPORT_HPP
#define SUPPORT_HPP

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <sstream>
#include <filesystem>
#include <map>
#include <set>
#include <algorithm>
#include <cmath>
#include <iomanip>

using namespace std;

// ============================================================================

// Substation interruption characteristics from Table I
struct SubstationInfo {
    string name;
    int totalInterruptions;
    int customersInterrupted;
    int customerHourInterruptions;
};

inline const vector<SubstationInfo> SUBSTATION_DATA = {
    {"EB", 27, 5769, 16224},
    {"OF", 22, 4413, 12780},
    {"HD", 18, 5990, 12621},
    {"TM", 16, 3436, 11415},
    {"RL", 12, 3529, 11980}
};

// Hospital to Substation mapping
inline const map<string, string> HOSPITAL_SUBSTATION = {
    {"H1", "EB"}, {"H2", "OF"}, {"H3", "RL"}, {"H4", "TM"}, {"H5", "HD"}
};

// ============================================================================
// DATE/TIME UTILITIES
// ============================================================================

struct DateTime {
    int year, month, day, hour, minute, second;
    
    DateTime() : year(0), month(0), day(0), hour(0), minute(0), second(0) {}
    
    // Parse format: "2022_04_23 02:41:01.647934"
    static DateTime parseTicketTime(const string& timeStr) {
        DateTime dt;
        if (timeStr.length() < 19) return dt;
        
        try {
            dt.year = stoi(timeStr.substr(0, 4));
            dt.month = stoi(timeStr.substr(5, 2));
            dt.day = stoi(timeStr.substr(8, 2));
            dt.hour = stoi(timeStr.substr(11, 2));
            dt.minute = stoi(timeStr.substr(14, 2));
            dt.second = stoi(timeStr.substr(17, 2));
        } catch (...) {}
        
        return dt;
    }
    
    // Parse format: "1/5/2022"
    static DateTime parseDate(const string& dateStr) {
        DateTime dt;
        stringstream ss(dateStr);
        char delim;
        ss >> dt.month >> delim >> dt.day >> delim >> dt.year;
        return dt;
    }
    
    // Convert to comparable integer (days since epoch approximation)
    long long toDays() const {
        return (long long)year * 365 + month * 30 + day;
    }
    
    // Convert to hours for energy calculations
    double toHours() const {
        return toDays() * 24.0 + hour + minute / 60.0 + second / 3600.0;
    }
    
    bool operator<(const DateTime& other) const {
        if (year != other.year) return year < other.year;
        if (month != other.month) return month < other.month;
        if (day != other.day) return day < other.day;
        if (hour != other.hour) return hour < other.hour;
        if (minute != other.minute) return minute < other.minute;
        return second < other.second;
    }
    
    bool operator<=(const DateTime& other) const {
        return !(other < *this);
    }
    
    bool operator>=(const DateTime& other) const {
        return !(*this < other);
    }
    
    string toString() const {
        stringstream ss;
        ss << setfill('0') << setw(4) << year << "-"
           << setw(2) << month << "-" << setw(2) << day;
        return ss.str();
    }
};

// ============================================================================
// TICKET DATABASE CLASSES
// ============================================================================

struct TicketLine {
    int lineNumber;
    string timestamp;
    string remark;
    
    TicketLine() : lineNumber(0) {}
    TicketLine(int ln, const string& ts, const string& rm) 
        : lineNumber(ln), timestamp(ts), remark(rm) {}
};

class Ticket {
public:
    string ticketId;
    string substation;
    string address;
    string status;       // e.g., "STRUCTURE=..., VOLTAGE=..., STATUS=..."
    DateTime startTime;
    DateTime endTime;
    vector<TicketLine> lines;
    
    // Extract key features for similarity comparison
    map<string, string> features;  // STRUCTURE, VOLTAGE, GROUND, etc.
    
    Ticket() {}
    
    void parseFeatures() {
        // Parse the status line to extract features
        stringstream ss(status);
        string token;
        while (getline(ss, token, ',')) {
            size_t eqPos = token.find('=');
            if (eqPos != string::npos) {
                string key = token.substr(0, eqPos);
                string value = token.substr(eqPos + 1);
                // Trim whitespace
                key.erase(0, key.find_first_not_of(" \t"));
                key.erase(key.find_last_not_of(" \t") + 1);
                value.erase(0, value.find_first_not_of(" \t"));
                value.erase(value.find_last_not_of(" \t") + 1);
                features[key] = value;
            }
        }
    }
    
    // Calculate similarity score with another ticket
    double similarityScore(const Ticket& other) const {
        double score = 0.0;
        int totalFeatures = 0;
        
        // Compare features
        for (const auto& [key, value] : features) {
            auto it = other.features.find(key);
            if (it != other.features.end()) {
                totalFeatures++;
                if (value == it->second) {
                    score += 1.0;
                } else {
                    // Partial match for numeric values
                    try {
                        double v1 = stod(value);
                        double v2 = stod(it->second);
                        double diff = abs(v1 - v2) / max(abs(v1), abs(v2));
                        score += (1.0 - min(diff, 1.0));
                    } catch (...) {
                        // String comparison - check partial match
                        if (value.find(it->second) != string::npos || 
                            it->second.find(value) != string::npos) {
                            score += 0.5;
                        }
                    }
                }
            }
        }
        
        return totalFeatures > 0 ? score / totalFeatures : 0.0;
    }
    
    // Get repair duration in hours
    double getRepairDuration() const {
        if (lines.empty()) return 0;
        DateTime start = DateTime::parseTicketTime(lines[0].timestamp);
        DateTime end = DateTime::parseTicketTime(lines.back().timestamp);
        return end.toHours() - start.toHours();
    }
    
    void display() const {
        cout << "\n========================================\n";
        cout << "Ticket ID: " << ticketId << "\n";
        cout << "Substation: " << substation << "\n";
        cout << "Address: " << address << "\n";
        cout << "Status: " << status << "\n";
        cout << "----------------------------------------\n";
        cout << left << setw(6) << "Line" << setw(28) << "Time" << "Remark\n";
        cout << "----------------------------------------\n";
        for (const auto& line : lines) {
            cout << left << setw(6) << line.lineNumber 
                 << setw(28) << line.timestamp 
                 << line.remark << "\n";
        }
        cout << "========================================\n";
    }
};

class TicketDatabase {
private:
    vector<Ticket> tickets;
    map<string, vector<int>> substationIndex;  // substation -> ticket indices
    map<string, int> ticketIdIndex;            // ticketId -> ticket index
    
public:
    // Load tickets from a folder
    void loadFromFolder(const string& folderPath) {
        cout << "Loading tickets from: " << folderPath << "\n";
        int count = 0;
        
        for (const auto& entry : filesystem::directory_iterator(folderPath)) {
            if (entry.path().extension() == ".csv") {
                loadTicketFromFile(entry.path().string());
                count++;
            }
        }
        
        cout << "Loaded " << count << " tickets.\n";
    }
    
    void loadTicketFromFile(const string& filePath) {
        ifstream file(filePath);
        if (!file.is_open()) {
            cerr << "Failed to open: " << filePath << "\n";
            return;
        }
        
        Ticket ticket;
        string line;
        int lineNum = 0;
        
        // Skip header
        getline(file, line);
        
        // Read first data line (line 1 with ticket info)
        if (getline(file, line)) {
            stringstream ss(line);
            string field;
            vector<string> fields;
            
            // Parse CSV with potential quoted fields
            bool inQuotes = false;
            string currentField;
            for (char c : line) {
                if (c == '"') {
                    inQuotes = !inQuotes;
                } else if (c == ',' && !inQuotes) {
                    fields.push_back(currentField);
                    currentField.clear();
                } else {
                    currentField += c;
                }
            }
            fields.push_back(currentField);
            
            if (fields.size() >= 3) {
                ticket.ticketId = fields[2];
                ticket.substation = ticket.ticketId.substr(0, 2);
                
                if (fields.size() >= 6) {
                    ticket.address = fields[4] + " " + fields[5];
                }
                
                ticket.lines.push_back(TicketLine(1, fields[1], fields[2]));
                
                if (!fields[1].empty()) {
                    ticket.startTime = DateTime::parseTicketTime(fields[1]);
                }
            }
        }
        
        // Read status line (line 2)
        if (getline(file, line)) {
            // Remove leading commas and quotes
            size_t start = line.find_first_not_of(",\"");
            if (start != string::npos) {
                ticket.status = line.substr(start);
                // Remove trailing quote
                if (!ticket.status.empty() && ticket.status.back() == '"') {
                    ticket.status.pop_back();
                }
            }
            ticket.parseFeatures();
        }
        
        // Read remaining comment lines
        while (getline(file, line)) {
            if (line.empty()) continue;
            
            stringstream ss(line);
            string lineNumStr, timestamp, remark;
            
            // Parse CSV
            bool inQuotes = false;
            string currentField;
            vector<string> fields;
            for (char c : line) {
                if (c == '"') {
                    inQuotes = !inQuotes;
                } else if (c == ',' && !inQuotes) {
                    fields.push_back(currentField);
                    currentField.clear();
                } else {
                    currentField += c;
                }
            }
            fields.push_back(currentField);
            
            if (fields.size() >= 3) {
                try {
                    int ln = stoi(fields[0]);
                    ticket.lines.push_back(TicketLine(ln, fields[1], fields[2]));
                    ticket.endTime = DateTime::parseTicketTime(fields[1]);
                } catch (...) {}
            }
        }
        
        // Add to database
        int idx = tickets.size();
        ticketIdIndex[ticket.ticketId] = idx;
        substationIndex[ticket.substation].push_back(idx);
        tickets.push_back(ticket);
        
        file.close();
    }
    
    // Function 1: Add a new ticket
    void addNewTicket(const string& ticketId, const string& substation, 
                      const string& address, const string& status,
                      const string& timestamp) {
        Ticket ticket;
        ticket.ticketId = ticketId;
        ticket.substation = substation;
        ticket.address = address;
        ticket.status = status;
        ticket.startTime = DateTime::parseTicketTime(timestamp);
        ticket.lines.push_back(TicketLine(1, timestamp, ticketId));
        ticket.parseFeatures();
        
        int idx = tickets.size();
        ticketIdIndex[ticket.ticketId] = idx;
        substationIndex[ticket.substation].push_back(idx);
        tickets.push_back(ticket);
        
        cout << "Ticket " << ticketId << " added successfully.\n";
    }
    
    // Function 2: Update ticket with new line
    void updateTicket(const string& ticketId, const string& timestamp, 
                      const string& comment) {
        auto it = ticketIdIndex.find(ticketId);
        if (it == ticketIdIndex.end()) {
            cout << "Ticket " << ticketId << " not found.\n";
            return;
        }
        
        Ticket& ticket = tickets[it->second];
        int newLineNum = ticket.lines.size() + 1;
        string remark = ticketId + ": Comment: " + comment;
        ticket.lines.push_back(TicketLine(newLineNum, timestamp, remark));
        ticket.endTime = DateTime::parseTicketTime(timestamp);
        
        cout << "Ticket " << ticketId << " updated with new comment.\n";
    }
    
    // Function 3: Display ticket content
    void displayTicket(const string& ticketId) const {
        auto it = ticketIdIndex.find(ticketId);
        if (it == ticketIdIndex.end()) {
            cout << "Ticket " << ticketId << " not found.\n";
            return;
        }
        tickets[it->second].display();
    }
    
    // Function 4: Display outages at a station within date range
    void displayOutagesInRange(const string& substation, 
                               const string& startDate, 
                               const string& endDate) const {
        DateTime start = DateTime::parseDate(startDate);
        DateTime end = DateTime::parseDate(endDate);
        
        auto it = substationIndex.find(substation);
        if (it == substationIndex.end()) {
            cout << "No tickets found for substation " << substation << "\n";
            return;
        }
        
        cout << "\nOutages at " << substation << " between " 
             << startDate << " and " << endDate << ":\n";
        cout << "========================================\n";
        
        int count = 0;
        for (int idx : it->second) {
            const Ticket& ticket = tickets[idx];
            if (ticket.startTime >= start && ticket.startTime <= end) {
                cout << "Ticket: " << ticket.ticketId 
                     << " | Start: " << ticket.startTime.toString()
                     << " | Lines: " << ticket.lines.size() << "\n";
                count++;
            }
        }
        
        cout << "----------------------------------------\n";
        cout << "Total: " << count << " outages found.\n";
    }
    
    // Function 5: Find Y most similar tickets at same substation
    vector<pair<double, string>> findSimilarTicketsSameSubstation(
            const string& ticketId, int Y) const {
        auto it = ticketIdIndex.find(ticketId);
        if (it == ticketIdIndex.end()) {
            cout << "Ticket " << ticketId << " not found.\n";
            return {};
        }
        
        const Ticket& refTicket = tickets[it->second];
        string substation = refTicket.substation;
        
        vector<pair<double, string>> similarities;
        
        auto subIt = substationIndex.find(substation);
        if (subIt != substationIndex.end()) {
            for (int idx : subIt->second) {
                if (tickets[idx].ticketId != ticketId) {
                    double score = refTicket.similarityScore(tickets[idx]);
                    similarities.push_back({score, tickets[idx].ticketId});
                }
            }
        }
        
        // Sort by similarity (descending)
        sort(similarities.begin(), similarities.end(), 
             [](const auto& a, const auto& b) { return a.first > b.first; });
        
        // Return top Y
        if (similarities.size() > (size_t)Y) {
            similarities.resize(Y);
        }
        
        return similarities;
    }
    
    // Function 6: Find Z most similar tickets at different substations
    vector<pair<double, string>> findSimilarTicketsOtherSubstations(
            const string& ticketId, int Z) const {
        auto it = ticketIdIndex.find(ticketId);
        if (it == ticketIdIndex.end()) {
            cout << "Ticket " << ticketId << " not found.\n";
            return {};
        }
        
        const Ticket& refTicket = tickets[it->second];
        string substation = refTicket.substation;
        
        vector<pair<double, string>> similarities;
        
        for (const auto& [sub, indices] : substationIndex) {
            if (sub != substation) {
                for (int idx : indices) {
                    double score = refTicket.similarityScore(tickets[idx]);
                    similarities.push_back({score, tickets[idx].ticketId});
                }
            }
        }
        
        // Sort by similarity (descending)
        sort(similarities.begin(), similarities.end(),
             [](const auto& a, const auto& b) { return a.first > b.first; });
        
        // Return top Z
        if (similarities.size() > (size_t)Z) {
            similarities.resize(Z);
        }
        
        return similarities;
    }
    
    // Function 7: Display K most frequent words in comments for a substation
    void displayFrequentWords(const string& substation, int K) const {
        map<string, int> wordCount;
        
        auto it = substationIndex.find(substation);
        if (it == substationIndex.end()) {
            cout << "No tickets found for substation " << substation << "\n";
            return;
        }
        
        // Stopwords to ignore
        set<string> stopwords = {"THE", "A", "AN", "IS", "ARE", "WAS", "WERE", 
                                  "BE", "BEEN", "BEING", "HAVE", "HAS", "HAD",
                                  "DO", "DOES", "DID", "WILL", "WOULD", "COULD",
                                  "SHOULD", "MAY", "MIGHT", "MUST", "SHALL",
                                  "TO", "OF", "IN", "FOR", "ON", "WITH", "AT",
                                  "BY", "FROM", "AS", "INTO", "THROUGH", "DURING",
                                  "BEFORE", "AFTER", "ABOVE", "BELOW", "BETWEEN",
                                  "AND", "OR", "BUT", "IF", "THEN", "ELSE",
                                  "COMMENT", "COMMENT:"};
        
        for (int idx : it->second) {
            for (const auto& line : tickets[idx].lines) {
                stringstream ss(line.remark);
                string word;
                while (ss >> word) {
                    // Clean word: remove punctuation, convert to uppercase
                    string cleanWord;
                    for (char c : word) {
                        if (isalnum(c)) {
                            cleanWord += toupper(c);
                        }
                    }
                    
                    if (cleanWord.length() > 2 && 
                        stopwords.find(cleanWord) == stopwords.end()) {
                        wordCount[cleanWord]++;
                    }
                }
            }
        }
        
        // Sort by frequency
        vector<pair<int, string>> sorted;
        for (const auto& [word, count] : wordCount) {
            sorted.push_back({count, word});
        }
        sort(sorted.begin(), sorted.end(), 
             [](const auto& a, const auto& b) { return a.first > b.first; });
        
        cout << "\nTop " << K << " most frequent words at substation " 
             << substation << ":\n";
        cout << "========================================\n";
        cout << left << setw(6) << "Rank" << setw(20) << "Word" << "Count\n";
        cout << "----------------------------------------\n";
        
        for (int i = 0; i < min(K, (int)sorted.size()); i++) {
            cout << left << setw(6) << (i + 1) 
                 << setw(20) << sorted[i].second 
                 << sorted[i].first << "\n";
        }
    }
    
    // Utility: Get estimated repair time based on similar tickets
    double estimateRepairTime(const string& ticketId) const {
        auto similar = findSimilarTicketsSameSubstation(ticketId, 5);
        auto otherSimilar = findSimilarTicketsOtherSubstations(ticketId, 5);
        
        double totalTime = 0;
        int count = 0;
        
        for (const auto& [score, tid] : similar) {
            auto it = ticketIdIndex.find(tid);
            if (it != ticketIdIndex.end()) {
                totalTime += tickets[it->second].getRepairDuration();
                count++;
            }
        }
        
        for (const auto& [score, tid] : otherSimilar) {
            auto it = ticketIdIndex.find(tid);
            if (it != ticketIdIndex.end()) {
                totalTime += tickets[it->second].getRepairDuration() * 0.5; // Lower weight
                count++;
            }
        }
        
        return count > 0 ? totalTime / count : 4.0; // Default 4 hours
    }
    
    // Get all tickets for a substation
    vector<const Ticket*> getTicketsForSubstation(const string& substation) const {
        vector<const Ticket*> result;
        auto it = substationIndex.find(substation);
        if (it != substationIndex.end()) {
            for (int idx : it->second) {
                result.push_back(&tickets[idx]);
            }
        }
        return result;
    }
    
    const vector<Ticket>& getAllTickets() const { return tickets; }
    
    int getTicketCount() const { return tickets.size(); }
    
    int getSubstationTicketCount(const string& substation) const {
        auto it = substationIndex.find(substation);
        return it != substationIndex.end() ? it->second.size() : 0;
    }
};

// ============================================================================
// SURGEON TEAM DATABASE CLASSES
// ============================================================================

struct Surgery {
    string surgeryType;
    int timeMinutes;
    int difficulty;     // 1-10
    DateTime startDate;
    DateTime endDate;
    
    Surgery() : timeMinutes(0), difficulty(1) {}
    Surgery(const string& type, int time, int diff, 
            const DateTime& start, const DateTime& end)
        : surgeryType(type), timeMinutes(time), difficulty(diff),
          startDate(start), endDate(end) {}
    
    double getPoints() const {
        return (double)difficulty;
    }
    
    double getHours() const {
        return timeMinutes / 60.0;
    }
    
    double getPointsPerHour() const {
        return getHours() > 0 ? getPoints() / getHours() : 0;
    }
};

class SurgeonTeam {
public:
    string teamName;
    string hospitalName;
    vector<string> surgeons;
    vector<Surgery> surgeries;
    
    SurgeonTeam() {}
    SurgeonTeam(const string& name, const string& hospital) 
        : teamName(name), hospitalName(hospital) {}
    
    void addSurgeon(const string& surgeonName) {
        surgeons.push_back(surgeonName);
    }
    
    bool removeSurgeon(const string& surgeonName) {
        auto it = find(surgeons.begin(), surgeons.end(), surgeonName);
        if (it != surgeons.end()) {
            surgeons.erase(it);
            return true;
        }
        return false;
    }
    
    void addSurgery(const Surgery& surgery) {
        surgeries.push_back(surgery);
    }
    
    double getTotalPoints() const {
        double total = 0;
        for (const auto& s : surgeries) {
            total += s.getPoints();
        }
        return total;
    }
    
    double getTotalHours() const {
        double total = 0;
        for (const auto& s : surgeries) {
            total += s.getHours();
        }
        return total;
    }
    
    double getAveragePointsPerHour() const {
        double hours = getTotalHours();
        return hours > 0 ? getTotalPoints() / hours : 0;
    }
    
    // Get average time for surgery of specific difficulty
    double getAverageTimeForDifficulty(int difficulty) const {
        double totalTime = 0;
        int count = 0;
        for (const auto& s : surgeries) {
            if (s.difficulty == difficulty) {
                totalTime += s.timeMinutes;
                count++;
            }
        }
        return count > 0 ? totalTime / count : 60.0; // Default 60 min
    }
    
    // Get average time across all surgeries
    double getOverallAverageTime() const {
        if (surgeries.empty()) return 60.0;
        double total = 0;
        for (const auto& s : surgeries) {
            total += s.timeMinutes;
        }
        return total / surgeries.size();
    }
    
    void displaySurgeries() const {
        cout << "\nSurgeries for Team " << teamName << " at " << hospitalName << ":\n";
        cout << "========================================\n";
        cout << left << setw(15) << "Type" << setw(12) << "Time(min)" 
             << setw(12) << "Difficulty" << "Points/Hr\n";
        cout << "----------------------------------------\n";
        
        for (const auto& s : surgeries) {
            cout << left << setw(15) << s.surgeryType 
                 << setw(12) << s.timeMinutes
                 << setw(12) << s.difficulty 
                 << fixed << setprecision(2) << s.getPointsPerHour() << "\n";
        }
        
        cout << "----------------------------------------\n";
        cout << "Total Points: " << getTotalPoints() << "\n";
        cout << "Total Hours: " << fixed << setprecision(2) << getTotalHours() << "\n";
        cout << "Average Points/Hour: " << fixed << setprecision(2) 
             << getAveragePointsPerHour() << "\n";
    }
};

class Hospital {
public:
    string hospitalName;
    string substation;
    double backupCapacity;  // CAP in energy units (hours of backup power)
    map<string, SurgeonTeam> teams;
    
    Hospital() : backupCapacity(10.0) {}
    Hospital(const string& name, const string& sub, double cap = 10.0)
        : hospitalName(name), substation(sub), backupCapacity(cap) {}
    
    void addTeam(const SurgeonTeam& team) {
        teams[team.teamName] = team;
    }
    
    bool removeTeam(const string& teamName) {
        return teams.erase(teamName) > 0;
    }
    
    SurgeonTeam* getTeam(const string& teamName) {
        auto it = teams.find(teamName);
        return it != teams.end() ? &it->second : nullptr;
    }
    
    double getTotalPointsPerHour() const {
        double total = 0;
        for (const auto& [name, team] : teams) {
            total += team.getAveragePointsPerHour();
        }
        return teams.empty() ? 0 : total / teams.size();
    }
    
    vector<Surgery> getSurgeriesInRange(const DateTime& start, 
                                         const DateTime& end) const {
        vector<Surgery> result;
        for (const auto& [name, team] : teams) {
            for (const auto& s : team.surgeries) {
                if (s.startDate >= start && s.startDate <= end) {
                    result.push_back(s);
                }
            }
        }
        return result;
    }
};

class SurgeonDatabase {
private:
    map<string, Hospital> hospitals;
    
public:
    // Load from CSV file
    void loadFromCSV(const string& filePath) {
        ifstream file(filePath);
        if (!file.is_open()) {
            cerr << "Failed to open hospital database: " << filePath << "\n";
            return;
        }
        
        string line;
        getline(file, line); // Skip header
        
        int count = 0;
        while (getline(file, line)) {
            if (line.empty()) continue;
            
            stringstream ss(line);
            string startDate, endDate, substation, hospital, team, 
                   surgeryType, timeStr, diffStr;
            
            getline(ss, startDate, ',');
            getline(ss, endDate, ',');
            getline(ss, substation, ',');
            getline(ss, hospital, ',');
            getline(ss, team, ',');
            getline(ss, surgeryType, ',');
            getline(ss, timeStr, ',');
            getline(ss, diffStr, ',');
            
            // Create hospital if not exists
            if (hospitals.find(hospital) == hospitals.end()) {
                hospitals[hospital] = Hospital(hospital, substation);
            }
            
            // Create team if not exists
            if (hospitals[hospital].teams.find(team) == 
                hospitals[hospital].teams.end()) {
                hospitals[hospital].teams[team] = SurgeonTeam(team, hospital);
            }
            
            // Add surgery
            try {
                int time = stoi(timeStr);
                int diff = stoi(diffStr);
                DateTime start = DateTime::parseDate(startDate);
                DateTime end = DateTime::parseDate(endDate);
                
                Surgery surgery(surgeryType, time, diff, start, end);
                hospitals[hospital].teams[team].addSurgery(surgery);
                count++;
            } catch (...) {}
        }
        
        cout << "Loaded " << count << " surgeries for " 
             << hospitals.size() << " hospitals.\n";
        
        file.close();
    }
    
    // Function 1: Add a new team to a hospital
    void addTeam(const string& hospitalName, const string& teamName) {
        if (hospitals.find(hospitalName) == hospitals.end()) {
            cout << "Hospital " << hospitalName << " not found. Creating...\n";
            hospitals[hospitalName] = Hospital(hospitalName, "");
        }
        
        if (hospitals[hospitalName].teams.find(teamName) != 
            hospitals[hospitalName].teams.end()) {
            cout << "Team " << teamName << " already exists.\n";
            return;
        }
        
        hospitals[hospitalName].teams[teamName] = SurgeonTeam(teamName, hospitalName);
        cout << "Team " << teamName << " added to " << hospitalName << ".\n";
    }
    
    // Function 2: Remove a team from a hospital
    void removeTeam(const string& hospitalName, const string& teamName) {
        auto it = hospitals.find(hospitalName);
        if (it == hospitals.end()) {
            cout << "Hospital " << hospitalName << " not found.\n";
            return;
        }
        
        if (it->second.removeTeam(teamName)) {
            cout << "Team " << teamName << " removed from " << hospitalName << ".\n";
        } else {
            cout << "Team " << teamName << " not found in " << hospitalName << ".\n";
        }
    }
    
    // Function 3: Add a surgeon to a team
    void addSurgeon(const string& hospitalName, const string& teamName, 
                    const string& surgeonName) {
        auto hIt = hospitals.find(hospitalName);
        if (hIt == hospitals.end()) {
            cout << "Hospital " << hospitalName << " not found.\n";
            return;
        }
        
        SurgeonTeam* team = hIt->second.getTeam(teamName);
        if (!team) {
            cout << "Team " << teamName << " not found.\n";
            return;
        }
        
        team->addSurgeon(surgeonName);
        cout << "Surgeon " << surgeonName << " added to team " << teamName << ".\n";
    }
    
    // Function 4: Remove a surgeon from a team
    void removeSurgeon(const string& hospitalName, const string& teamName, 
                       const string& surgeonName) {
        auto hIt = hospitals.find(hospitalName);
        if (hIt == hospitals.end()) {
            cout << "Hospital " << hospitalName << " not found.\n";
            return;
        }
        
        SurgeonTeam* team = hIt->second.getTeam(teamName);
        if (!team) {
            cout << "Team " << teamName << " not found.\n";
            return;
        }
        
        if (team->removeSurgeon(surgeonName)) {
            cout << "Surgeon " << surgeonName << " removed from team " 
                 << teamName << ".\n";
        } else {
            cout << "Surgeon " << surgeonName << " not found in team " 
                 << teamName << ".\n";
        }
    }
    
    // Function 5: Add a completed surgery
    void addSurgery(const string& hospitalName, const string& teamName,
                    const string& surgeryType, int timeMinutes, int difficulty) {
        auto hIt = hospitals.find(hospitalName);
        if (hIt == hospitals.end()) {
            cout << "Hospital " << hospitalName << " not found.\n";
            return;
        }
        
        SurgeonTeam* team = hIt->second.getTeam(teamName);
        if (!team) {
            cout << "Team " << teamName << " not found.\n";
            return;
        }
        
        DateTime now;
        now.year = 2022; now.month = 1; now.day = 15;
        Surgery surgery(surgeryType, timeMinutes, difficulty, now, now);
        team->addSurgery(surgery);
        
        cout << "Surgery added to team " << teamName << ".\n";
    }
    
    // Function 6: Display surgeries for a team
    void displayTeamSurgeries(const string& hospitalName, 
                              const string& teamName) const {
        auto hIt = hospitals.find(hospitalName);
        if (hIt == hospitals.end()) {
            cout << "Hospital " << hospitalName << " not found.\n";
            return;
        }
        
        auto tIt = hIt->second.teams.find(teamName);
        if (tIt == hIt->second.teams.end()) {
            cout << "Team " << teamName << " not found.\n";
            return;
        }
        
        tIt->second.displaySurgeries();
    }
    
    // Function 7: Display surgeries at hospital in date range
    void displayHospitalSurgeriesInRange(const string& hospitalName,
                                          const string& startDate,
                                          const string& endDate) const {
        auto hIt = hospitals.find(hospitalName);
        if (hIt == hospitals.end()) {
            cout << "Hospital " << hospitalName << " not found.\n";
            return;
        }
        
        DateTime start = DateTime::parseDate(startDate);
        DateTime end = DateTime::parseDate(endDate);
        
        vector<Surgery> surgeries = hIt->second.getSurgeriesInRange(start, end);
        
        cout << "\nSurgeries at " << hospitalName << " between " 
             << startDate << " and " << endDate << ":\n";
        cout << "========================================\n";
        cout << left << setw(15) << "Type" << setw(12) << "Time(min)" 
             << setw(12) << "Difficulty" << "Date\n";
        cout << "----------------------------------------\n";
        
        for (const auto& s : surgeries) {
            cout << left << setw(15) << s.surgeryType 
                 << setw(12) << s.timeMinutes
                 << setw(12) << s.difficulty 
                 << s.startDate.toString() << "\n";
        }
        
        cout << "----------------------------------------\n";
        cout << "Total: " << surgeries.size() << " surgeries.\n";
    }
    
    // Function 8: Display all teams ranked by points per hour
    void displayTeamsRankedByPerformance() const {
        vector<tuple<double, string, string>> rankings; // pph, team, hospital
        
        for (const auto& [hName, hospital] : hospitals) {
            for (const auto& [tName, team] : hospital.teams) {
                double pph = team.getAveragePointsPerHour();
                rankings.push_back({pph, tName, hName});
            }
        }
        
        sort(rankings.begin(), rankings.end(),
             [](const auto& a, const auto& b) { 
                 return get<0>(a) > get<0>(b); 
             });
        
        cout << "\nAll Teams Ranked by Average Points per Hour:\n";
        cout << "========================================\n";
        cout << left << setw(6) << "Rank" << setw(10) << "Team" 
             << setw(12) << "Hospital" << "Points/Hour\n";
        cout << "----------------------------------------\n";
        
        int rank = 1;
        for (const auto& [pph, team, hospital] : rankings) {
            cout << left << setw(6) << rank++
                 << setw(10) << team 
                 << setw(12) << hospital
                 << fixed << setprecision(2) << pph << "\n";
        }
    }
    
    // Set backup capacity for a hospital
    void setBackupCapacity(const string& hospitalName, double capacity) {
        auto it = hospitals.find(hospitalName);
        if (it != hospitals.end()) {
            it->second.backupCapacity = capacity;
            cout << "Backup capacity for " << hospitalName 
                 << " set to " << capacity << " hours.\n";
        }
    }
    
    // Get hospital by name
    Hospital* getHospital(const string& name) {
        auto it = hospitals.find(name);
        return it != hospitals.end() ? &it->second : nullptr;
    }
    
    const map<string, Hospital>& getAllHospitals() const { return hospitals; }
    
    // Get hospital for a substation
    Hospital* getHospitalForSubstation(const string& substation) {
        for (auto& [name, hospital] : hospitals) {
            if (hospital.substation == substation) {
                return &hospital;
            }
        }
        return nullptr;
    }
};

// ============================================================================
// OPTIMIZATION ALGORITHMS
// ============================================================================

#endif
