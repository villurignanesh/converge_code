/*
 * ESE 224 - Main: UI, OutagePredictor, runEvalMode, main
 */
#include "support.hpp"
#include "initial_program.h"
#include <sstream>

class OutagePredictor {
public:
    // Outage causes from Figure 1 (simplified percentages)
    static const map<string, double> OUTAGE_CAUSES;
    
    static void predictNextYear(TicketDatabase& ticketDB, 
                                 SurgeonDatabase& surgeonDB) {
        cout << "\n========================================\n";
        cout << "NEXT YEAR PREDICTIONS\n";
        cout << "========================================\n";
        
        // Analyze historical outage patterns
        map<string, int> outagesBySubstation;
        map<string, double> avgRepairTimeBySubstation;
        
        for (const auto& sub : SUBSTATION_DATA) {
            auto tickets = ticketDB.getTicketsForSubstation(sub.name);
            outagesBySubstation[sub.name] = tickets.size();
            
            double totalTime = 0;
            int count = 0;
            for (const auto* t : tickets) {
                double duration = t->getRepairDuration();
                if (duration > 0) {
                    totalTime += duration;
                    count++;
                }
            }
            avgRepairTimeBySubstation[sub.name] = count > 0 ? totalTime / count : 4.0;
        }
        
        cout << "\n1. Predicted Outages by Substation:\n";
        cout << "----------------------------------------\n";
        cout << left << setw(12) << "Substation" << setw(15) << "Historical"
             << setw(15) << "Predicted" << "Avg Repair\n";
        cout << "----------------------------------------\n";
        
        int totalPredictedOutages = 0;
        double totalPredictedDowntime = 0;
        
        for (const auto& sub : SUBSTATION_DATA) {
            int historical = outagesBySubstation[sub.name];
            // Simple prediction: similar to historical with slight growth
            int predicted = (int)(historical * 1.05);
            double avgRepair = avgRepairTimeBySubstation[sub.name];
            
            totalPredictedOutages += predicted;
            totalPredictedDowntime += predicted * avgRepair;
            
            cout << left << setw(12) << sub.name 
                 << setw(15) << historical
                 << setw(15) << predicted
                 << fixed << setprecision(1) << avgRepair << " hrs\n";
        }
        
        cout << "\n2. Predicted Outage Causes:\n";
        cout << "----------------------------------------\n";
        cout << left << setw(25) << "Cause" << "Percentage\n";
        cout << "----------------------------------------\n";
        
        for (const auto& [cause, pct] : OUTAGE_CAUSES) {
            cout << left << setw(25) << cause 
                 << fixed << setprecision(1) << (pct * 100) << "%\n";
        }
        
        cout << "\n3. Hospital Impact Predictions:\n";
        cout << "----------------------------------------\n";
        
        for (const auto& [hName, hospital] : surgeonDB.getAllHospitals()) {
            string sub = hospital.substation;
            int outages = (int)(outagesBySubstation[sub] * 1.05);
            double avgDown = avgRepairTimeBySubstation[sub];
            double totalDown = outages * avgDown;
            
            // Estimate surgeries affected
            double surgeriesPerDay = 0;
            for (const auto& [tName, team] : hospital.teams) {
                surgeriesPerDay += team.surgeries.size() / 10.0; // ~10 days data
            }
            
            double surgeriesAffected = surgeriesPerDay * (totalDown / 24.0);
            
            cout << "\n" << hName << " (Substation: " << sub << "):\n";
            cout << "  Predicted outages: " << outages << "\n";
            cout << "  Total downtime: " << fixed << setprecision(1) 
                 << totalDown << " hours\n";
            cout << "  Surgeries potentially affected: " 
                 << setprecision(0) << surgeriesAffected << "\n";
            
            // Team performance during outages
            cout << "  Team performance during outages:\n";
            for (const auto& [tName, team] : hospital.teams) {
                double pph = team.getAveragePointsPerHour();
                double potentialPoints = pph * hospital.backupCapacity;
                cout << "    " << tName << ": " << fixed << setprecision(2) 
                     << pph << " pts/hr, Max output during backup: "
                     << potentialPoints << " pts\n";
            }
        }
        
        cout << "\n4. Customer Impact Summary:\n";
        cout << "----------------------------------------\n";
        
        double totalCustomerHours = 0;
        for (const auto& sub : SUBSTATION_DATA) {
            int predicted = (int)(outagesBySubstation[sub.name] * 1.05);
            double avgRepair = avgRepairTimeBySubstation[sub.name];
            double custHrs = predicted * avgRepair * sub.customersInterrupted;
            totalCustomerHours += custHrs;
            
            cout << sub.name << ": " << fixed << setprecision(0) 
                 << custHrs << " customer-hours\n";
        }
        
        cout << "----------------------------------------\n";
        cout << "Total predicted customer-hour interruptions: " 
             << fixed << setprecision(0) << totalCustomerHours << "\n";
    }
};

const map<string, double> OutagePredictor::OUTAGE_CAUSES = {
    {"Trees/Branches", 0.35},
    {"Equipment Failure", 0.25},
    {"Vehicle Accidents", 0.15},
    {"Weather", 0.12},
    {"Animals", 0.08},
    {"Other", 0.05}
};

void displayMainMenu() {
    cout << "\n========================================\n";
    cout << "POWER GRID MANAGEMENT SYSTEM\n";
    cout << "========================================\n";
    cout << "1.  Ticket Database Operations\n";
    cout << "2.  Surgeon Team Database Operations\n";
    cout << "3.  Power Optimization (Step 3)\n";
    cout << "4.  Crew Dispatching (Step 4)\n";
    cout << "5.  Next Year Predictions (Step 5)\n";
    cout << "6.  Run All Analyses\n";
    cout << "0.  Exit\n";
    cout << "----------------------------------------\n";
    cout << "Enter choice: ";
}

void displayTicketMenu() {
    cout << "\n--- TICKET DATABASE MENU ---\n";
    cout << "1. Display ticket by ID\n";
    cout << "2. Display outages in date range\n";
    cout << "3. Find similar tickets (same substation)\n";
    cout << "4. Find similar tickets (other substations)\n";
    cout << "5. Display frequent words\n";
    cout << "6. Add new ticket\n";
    cout << "7. Update ticket\n";
    cout << "8. Display statistics\n";
    cout << "0. Back\n";
    cout << "Choice: ";
}

void displaySurgeonMenu() {
    cout << "\n--- SURGEON DATABASE MENU ---\n";
    cout << "1. Add team to hospital\n";
    cout << "2. Remove team from hospital\n";
    cout << "3. Add surgeon to team\n";
    cout << "4. Remove surgeon from team\n";
    cout << "5. Add surgery record\n";
    cout << "6. Display team surgeries\n";
    cout << "7. Display hospital surgeries in range\n";
    cout << "8. Display teams ranked by performance\n";
    cout << "9. Set hospital backup capacity\n";
    cout << "0. Back\n";
    cout << "Choice: ";
}

void handleTicketMenu(TicketDatabase& ticketDB) {
    int choice;
    do {
        displayTicketMenu();
        cin >> choice;
        cin.ignore();
        
        string ticketId, substation, startDate, endDate, input;
        int param;
        
        switch (choice) {
            case 1:
                cout << "Enter ticket ID: ";
                getline(cin, ticketId);
                ticketDB.displayTicket(ticketId);
                break;
                
            case 2:
                cout << "Enter substation (EB/OF/RL/TM/HD): ";
                getline(cin, substation);
                cout << "Enter start date (M/D/YYYY): ";
                getline(cin, startDate);
                cout << "Enter end date (M/D/YYYY): ";
                getline(cin, endDate);
                ticketDB.displayOutagesInRange(substation, startDate, endDate);
                break;
                
            case 3:
                cout << "Enter ticket ID: ";
                getline(cin, ticketId);
                cout << "Enter Y (number of similar tickets): ";
                cin >> param;
                {
                    auto similar = ticketDB.findSimilarTicketsSameSubstation(ticketId, param);
                    cout << "\nTop " << param << " similar tickets at same substation:\n";
                    for (const auto& [score, tid] : similar) {
                        cout << "  " << tid << " (similarity: " 
                             << fixed << setprecision(2) << score << ")\n";
                    }
                }
                break;
                
            case 4:
                cout << "Enter ticket ID: ";
                getline(cin, ticketId);
                cout << "Enter Z (number of similar tickets): ";
                cin >> param;
                {
                    auto similar = ticketDB.findSimilarTicketsOtherSubstations(ticketId, param);
                    cout << "\nTop " << param << " similar tickets at other substations:\n";
                    for (const auto& [score, tid] : similar) {
                        cout << "  " << tid << " (similarity: " 
                             << fixed << setprecision(2) << score << ")\n";
                    }
                }
                break;
                
            case 5:
                cout << "Enter substation (EB/OF/RL/TM/HD): ";
                getline(cin, substation);
                cout << "Enter K (number of words): ";
                cin >> param;
                ticketDB.displayFrequentWords(substation, param);
                break;
                
            case 6:
                {
                    string addr, status, timestamp;
                    cout << "Enter ticket ID: ";
                    getline(cin, ticketId);
                    cout << "Enter substation: ";
                    getline(cin, substation);
                    cout << "Enter address: ";
                    getline(cin, addr);
                    cout << "Enter status: ";
                    getline(cin, status);
                    cout << "Enter timestamp (YYYY_MM_DD HH:MM:SS): ";
                    getline(cin, timestamp);
                    ticketDB.addNewTicket(ticketId, substation, addr, status, timestamp);
                }
                break;
                
            case 7:
                {
                    string comment, timestamp;
                    cout << "Enter ticket ID: ";
                    getline(cin, ticketId);
                    cout << "Enter timestamp: ";
                    getline(cin, timestamp);
                    cout << "Enter comment: ";
                    getline(cin, comment);
                    ticketDB.updateTicket(ticketId, timestamp, comment);
                }
                break;
                
            case 8:
                cout << "\n--- TICKET DATABASE STATISTICS ---\n";
                cout << "Total tickets: " << ticketDB.getTicketCount() << "\n";
                for (const auto& sub : SUBSTATION_DATA) {
                    cout << "  " << sub.name << ": " 
                         << ticketDB.getSubstationTicketCount(sub.name) << " tickets\n";
                }
                break;
        }
    } while (choice != 0);
}

void handleSurgeonMenu(SurgeonDatabase& surgeonDB) {
    int choice;
    do {
        displaySurgeonMenu();
        cin >> choice;
        cin.ignore();
        
        string hospital, team, surgeon, surgeryType, startDate, endDate;
        int time, difficulty;
        double capacity;
        
        switch (choice) {
            case 1:
                cout << "Enter hospital name: ";
                getline(cin, hospital);
                cout << "Enter team name: ";
                getline(cin, team);
                surgeonDB.addTeam(hospital, team);
                break;
                
            case 2:
                cout << "Enter hospital name: ";
                getline(cin, hospital);
                cout << "Enter team name: ";
                getline(cin, team);
                surgeonDB.removeTeam(hospital, team);
                break;
                
            case 3:
                cout << "Enter hospital name: ";
                getline(cin, hospital);
                cout << "Enter team name: ";
                getline(cin, team);
                cout << "Enter surgeon name: ";
                getline(cin, surgeon);
                surgeonDB.addSurgeon(hospital, team, surgeon);
                break;
                
            case 4:
                cout << "Enter hospital name: ";
                getline(cin, hospital);
                cout << "Enter team name: ";
                getline(cin, team);
                cout << "Enter surgeon name: ";
                getline(cin, surgeon);
                surgeonDB.removeSurgeon(hospital, team, surgeon);
                break;
                
            case 5:
                cout << "Enter hospital name: ";
                getline(cin, hospital);
                cout << "Enter team name: ";
                getline(cin, team);
                cout << "Enter surgery type: ";
                getline(cin, surgeryType);
                cout << "Enter time (minutes): ";
                cin >> time;
                cout << "Enter difficulty (1-10): ";
                cin >> difficulty;
                surgeonDB.addSurgery(hospital, team, surgeryType, time, difficulty);
                break;
                
            case 6:
                cout << "Enter hospital name: ";
                getline(cin, hospital);
                cout << "Enter team name: ";
                getline(cin, team);
                surgeonDB.displayTeamSurgeries(hospital, team);
                break;
                
            case 7:
                cout << "Enter hospital name: ";
                getline(cin, hospital);
                cout << "Enter start date (M/D/YYYY): ";
                getline(cin, startDate);
                cout << "Enter end date (M/D/YYYY): ";
                getline(cin, endDate);
                surgeonDB.displayHospitalSurgeriesInRange(hospital, startDate, endDate);
                break;
                
            case 8:
                surgeonDB.displayTeamsRankedByPerformance();
                break;
                
            case 9:
                cout << "Enter hospital name: ";
                getline(cin, hospital);
                cout << "Enter backup capacity (hours): ";
                cin >> capacity;
                surgeonDB.setBackupCapacity(hospital, capacity);
                break;
        }
    } while (choice != 0);
}



int main(int argc, char** argv) {
    bool evalMode = false;
    string evalTickets = "tickets";
    string evalHospital = "HospitalDatabase_V1.1.csv";
    double evalOutageHours = 5.0;
    int evalCrews = 3;

    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "--eval") {
            evalMode = true;
        } else if (arg == "--tickets" && i + 1 < argc) {
            evalTickets = argv[++i];
        } else if (arg == "--hospital" && i + 1 < argc) {
            evalHospital = argv[++i];
        } else if (arg == "--outage-hours" && i + 1 < argc) {
            evalOutageHours = stod(argv[++i]);
        } else if (arg == "--crews" && i + 1 < argc) {
            evalCrews = stoi(argv[++i]);
        }
    }

    if (evalMode) {
        TicketDatabase ticketDB;
        SurgeonDatabase surgeonDB;

        {
            struct CoutSilencer {
                std::streambuf* old;
                std::ostringstream sink;
                CoutSilencer() : old(nullptr) {
                    old = std::cout.rdbuf(sink.rdbuf());
                }
                ~CoutSilencer() { std::cout.rdbuf(old); }
            } silencer;

            if (filesystem::exists(evalTickets)) {
                ticketDB.loadFromFolder(evalTickets);
            }
            if (filesystem::exists(evalHospital)) {
                surgeonDB.loadFromCSV(evalHospital);
            }

            surgeonDB.setBackupCapacity("H1", 8.0);
            surgeonDB.setBackupCapacity("H2", 10.0);
            surgeonDB.setBackupCapacity("H3", 6.0);
            surgeonDB.setBackupCapacity("H4", 12.0);
            surgeonDB.setBackupCapacity("H5", 9.0);
        }

        auto powerEval = evaluatePowerDistribution(
            surgeonDB, evalOutageHours, false);
        auto crewEval = evaluateInterruptionsWithHospitals(
            ticketDB, surgeonDB, evalCrews, false);

        std::ostringstream out;
        out << "{";
        out << "\"power\":{";
        out << "\"total_points\":" << fixed << setprecision(4) << powerEval.totalPoints << ",";
        out << "\"energy_used\":" << fixed << setprecision(4) << powerEval.totalEnergyUsed << ",";
        out << "\"surgeries_scheduled\":" << powerEval.surgeriesScheduled << ",";
        out << "\"jobs_total\":" << powerEval.jobsTotal;
        out << "},";
        out << "\"crew\":{";
        out << "\"customer_hours\":" << fixed << setprecision(4) << crewEval.totalCustomerHours << ",";
        out << "\"assignments\":{";
        bool first = true;
        for (const auto& [sub, cnt] : crewEval.crewsAssigned) {
            if (!first) out << ",";
            first = false;
            out << "\"" << sub << "\":" << cnt;
        }
        out << "}";
        out << "}";
        out << "}";
        std::cout << out.str() << std::endl;
        return 0;
    }

    cout << "========================================\n";
    cout << "ESE 224 - Power Grid Management System\n";
    cout << "========================================\n\n";
    
    // Initialize databases
    TicketDatabase ticketDB;
    SurgeonDatabase surgeonDB;
    
    // Get the path to the tickets folder
    string ticketsPath;
    cout << "Enter path to tickets folder (or press Enter for default): ";
    getline(cin, ticketsPath);
    
    if (ticketsPath.empty()) {
        // Try to find tickets folder in current directory or parent
        if (filesystem::exists("tickets")) {
            ticketsPath = "tickets";
        } else if (filesystem::exists("../tickets")) {
            ticketsPath = "../tickets";
        } else {
            cout << "Please enter the full path to tickets folder: ";
            getline(cin, ticketsPath);
        }
    }
    
    // Load ticket database
    if (filesystem::exists(ticketsPath)) {
        ticketDB.loadFromFolder(ticketsPath);
    } else {
        cout << "Warning: Tickets folder not found. Some features may not work.\n";
    }
    
    // Get the path to the hospital database
    string hospitalPath;
    cout << "Enter path to hospital database CSV (or press Enter for default): ";
    getline(cin, hospitalPath);
    
    if (hospitalPath.empty()) {
        if (filesystem::exists("HospitalDatabase_V1.1.csv")) {
            hospitalPath = "HospitalDatabase_V1.1.csv";
        } else if (filesystem::exists("../HospitalDatabase_V1.1.csv")) {
            hospitalPath = "../HospitalDatabase_V1.1.csv";
        }
    }
    
    // Load surgeon database
    if (!hospitalPath.empty() && filesystem::exists(hospitalPath)) {
        surgeonDB.loadFromCSV(hospitalPath);
    } else {
        cout << "Warning: Hospital database not found. Some features may not work.\n";
    }
    
    // Set default backup capacities (CAP)
    surgeonDB.setBackupCapacity("H1", 8.0);
    surgeonDB.setBackupCapacity("H2", 10.0);
    surgeonDB.setBackupCapacity("H3", 6.0);
    surgeonDB.setBackupCapacity("H4", 12.0);
    surgeonDB.setBackupCapacity("H5", 9.0);
    
    int choice;
    do {
        displayMainMenu();
        cin >> choice;
        cin.ignore();
        
        switch (choice) {
            case 1:
                handleTicketMenu(ticketDB);
                break;
                
            case 2:
                handleSurgeonMenu(surgeonDB);
                break;
                
            case 3:
                {
                    double outageHours;
                    cout << "Enter estimated outage duration (hours): ";
                    cin >> outageHours;
                    evaluatePowerDistribution(surgeonDB, outageHours, true);
                }
                break;
                
            case 4:
                {
                    int crews;
                    cout << "Enter total available crews (TOT): ";
                    cin >> crews;
                    cout << "\n--- Basic Dispatching ---\n";
                    evaluateInterruptions(ticketDB, crews, true);
                    cout << "\n--- Extended Dispatching (with Hospital Priority) ---\n";
                    evaluateInterruptionsWithHospitals(ticketDB, surgeonDB, crews, true);
                }
                break;
                
            case 5:
                OutagePredictor::predictNextYear(ticketDB, surgeonDB);
                break;
                
            case 6:
                cout << "\n========== RUNNING ALL ANALYSES ==========\n";
                
                // Display database statistics
                cout << "\n--- Database Statistics ---\n";
                cout << "Total tickets: " << ticketDB.getTicketCount() << "\n";
                for (const auto& sub : SUBSTATION_DATA) {
                    cout << "  " << sub.name << ": " 
                         << ticketDB.getSubstationTicketCount(sub.name) << " tickets\n";
                }
                
                // Display team rankings
                surgeonDB.displayTeamsRankedByPerformance();
                
                // Run power optimization
                evaluatePowerDistribution(surgeonDB, 5.0, true);
                
                // Run crew dispatching
                evaluateInterruptions(ticketDB, 3, true);
                evaluateInterruptionsWithHospitals(ticketDB, surgeonDB, 3, true);
                
                // Run predictions
                OutagePredictor::predictNextYear(ticketDB, surgeonDB);
                break;
                
            case 0:
                cout << "Exiting program...\n";
                break;
                
            default:
                cout << "Invalid choice. Please try again.\n";
        }
    } while (choice != 0);
    
    return 0;
}
