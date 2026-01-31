/*
 * ESE 224 - Initial Program: GREEDY optimization algorithms only
 * Evolvable: replace with DP, MCMF, or other approaches.
 */
#include "initial_program.h"

// ============================================================================
// POWER OPTIMIZATION (Greedy by density)
// ============================================================================

PowerEval evaluatePowerDistribution(SurgeonDatabase &surgeonDB,
                                    double estimatedOutageHours,
                                    bool verbose)
{
    PowerEval agg;
    if (verbose)
    {
        cout << "\n========================================\n";
        cout << "POWER OPTIMIZATION (Greedy by density)\n";
        cout << "Estimated Outage Duration: " << estimatedOutageHours << " hours\n";
        cout << "========================================\n";
    }

    auto safePos = [](double x, double fallback)
    {
        if (!(x > 0.0) || std::isnan(x) || std::isinf(x))
            return fallback;
        return x;
    };

    for (const auto &[hName, hospital] : surgeonDB.getAllHospitals())
    {
        if (verbose)
        {
            cout << "\nHospital: " << hName << " (CAP: " << hospital.backupCapacity << " hours)\n";
            cout << "----------------------------------------\n";
        }

        if (hospital.teams.empty())
        {
            if (verbose)
                cout << "No teams available.\n";
            continue;
        }

        int capMin = (int)floor(max(0.0, safePos(hospital.backupCapacity, 0.0)) * 60.0 + 1e-9);
        if (capMin <= 0)
        {
            if (verbose)
                cout << "No backup capacity.\n";
            continue;
        }

        struct JobType
        {
            string team;
            int diff;
            int timeMin;
            double timeH;
            double density;
        };

        map<int, int> diffSeen;
        int totalHist = 0;
        for (const auto &[tName, team] : hospital.teams)
        {
            for (const auto &s : team.surgeries)
            {
                diffSeen[s.difficulty]++;
                totalHist++;
            }
        }
        if (totalHist == 0)
        {
            if (verbose)
                cout << "No historical surgeries to estimate.\n";
            continue;
        }

        vector<JobType> types;
        types.reserve(256);

        for (int diff = 1; diff <= 10; diff++)
        {
            if (diffSeen.find(diff) == diffSeen.end())
                continue;
            struct Cand
            {
                string team;
                double avgMin;
                double density;
            };
            vector<Cand> cands;
            for (const auto &[tName, team] : hospital.teams)
            {
                double avgMin = team.getAverageTimeForDifficulty(diff);
                if (avgMin > 0 && !std::isnan(avgMin) && !std::isinf(avgMin))
                {
                    double tmin = max(5.0, min(24.0 * 60.0, avgMin));
                    double dens = (double)diff / (tmin / 60.0);
                    cands.push_back({tName, tmin, dens});
                }
            }
            if (cands.empty())
                continue;
            sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b)
                 {
                    if (a.density != b.density) return a.density > b.density;
                    return a.avgMin < b.avgMin; });
            int take = (int)min<size_t>(3, cands.size());
            for (int k = 0; k < take; k++)
            {
                int tmin = max(5, min(24 * 60, (int)llround(cands[k].avgMin)));
                double th = tmin / 60.0;
                types.push_back({cands[k].team, diff, tmin, th, (double)diff / th});
            }
        }

        if (types.empty())
        {
            if (verbose)
                cout << "No feasible job types.\n";
            continue;
        }

        sort(types.begin(), types.end(), [](const JobType &a, const JobType &b)
             {
                if (a.team != b.team) return a.team < b.team;
                if (a.diff != b.diff) return a.diff < b.diff;
                return a.timeMin < b.timeMin; });
        types.erase(unique(types.begin(), types.end(), [](const JobType &a, const JobType &b)
                           { return a.team == b.team && a.diff == b.diff && a.timeMin == b.timeMin; }),
                    types.end());

        struct Job
        {
            string team;
            int diff;
            int timeMin;
            double timeH;
            double density;
        };

        // GREEDY: by density with team diversification
        map<string, vector<JobType>> byTeam;
        for (const auto &t : types)
            byTeam[t.team].push_back(t);
        vector<string> teams;
        for (const auto &[team, _] : byTeam)
            teams.push_back(team);
        sort(teams.begin(), teams.end());

        vector<JobType> pool;
        for (const auto &team : teams)
        {
            for (const auto &jt : byTeam[team])
                pool.push_back(jt);
        }
        sort(pool.begin(), pool.end(), [](const JobType &a, const JobType &b)
             {
                if (a.density != b.density) return a.density > b.density;
                if (a.diff != b.diff) return a.diff > b.diff;
                return a.timeMin < b.timeMin; });

        vector<Job> bestJobs;
        int usedMin = 0;
        map<string, int> teamCount;
        for (const auto &t : teams)
            teamCount[t] = 0;

        while (true)
        {
            int bestIdx = -1;
            double bestScore = -1e300;
            for (int i = 0; i < (int)pool.size(); i++)
            {
                const auto &it = pool[i];
                if (usedMin + it.timeMin > capMin)
                    continue;
                double penalty = 1.0 + 0.15 * (double)teamCount[it.team];
                double sc = it.density / penalty;
                if (sc > bestScore)
                {
                    bestScore = sc;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0)
                break;
            const auto &it = pool[bestIdx];
            bestJobs.push_back({it.team, it.diff, it.timeMin, it.timeH, it.density});
            usedMin += it.timeMin;
            teamCount[it.team]++;
        }

        double bestPts = 0.0, bestUsedH = 0.0;
        for (const auto &j : bestJobs)
        {
            bestPts += (double)j.diff;
            bestUsedH += j.timeH;
        }
        bestUsedH = min(bestUsedH, safePos(hospital.backupCapacity, 0.0));

        agg.totalPoints += max(0.0, bestPts);
        agg.totalEnergyUsed += max(0.0, bestUsedH);
        agg.surgeriesScheduled += (int)bestJobs.size();
        agg.jobsTotal += (int)bestJobs.size();

        if (verbose)
        {
            cout << "  Surgeries scheduled: " << bestJobs.size() << "\n";
            cout << "  Total points: " << fixed << setprecision(2) << bestPts << "\n";
        }
    }
    return agg;
}

// ============================================================================
// CREW DISPATCHING (Greedy marginal benefit)
// ============================================================================

CrewEval evaluateInterruptions(TicketDatabase &ticketDB, int totalCrews, bool verbose)
{
    if (verbose)
    {
        cout << "\n========================================\n";
        cout << "CREW DISPATCHING (Greedy marginal benefit)\n";
        cout << "Available Crews: " << totalCrews << "\n";
        cout << "========================================\n";
    }
    struct OutageInfo
    {
        string substation;
        double estimatedRepairTime;
        int customersAffected;
    };
    vector<OutageInfo> outages;
    for (const auto &sub : SUBSTATION_DATA)
    {
        OutageInfo info;
        info.substation = sub.name;
        info.customersAffected = sub.customersInterrupted;
        auto tickets = ticketDB.getTicketsForSubstation(sub.name);
        double totalTime = 0;
        int count = 0;
        for (const auto *t : tickets)
        {
            double d = t->getRepairDuration();
            if (d > 0)
            {
                totalTime += d;
                count++;
            }
        }
        info.estimatedRepairTime = count > 0 ? totalTime / count : 4.0;
        outages.push_back(info);
    }

    map<string, int> crewsAssigned;
    for (const auto &o : outages)
        crewsAssigned[o.substation] = 0;

    for (int c = 0; c < totalCrews; c++)
    {
        string bestSub;
        double bestDelta = 0.0;
        for (const auto &o : outages)
        {
            int cur = crewsAssigned[o.substation];
            double base = o.estimatedRepairTime;
            double curT = cur > 0 ? base / sqrt(cur + 1) : base * 2.0;
            double nextT = base / sqrt(cur + 2);
            double delta = o.customersAffected * (curT - nextT);
            if (delta > bestDelta)
            {
                bestDelta = delta;
                bestSub = o.substation;
            }
        }
        if (bestSub.empty())
            break;
        crewsAssigned[bestSub]++;
    }

    double totalCH = 0.0;
    for (const auto &o : outages)
    {
        int crews = crewsAssigned[o.substation];
        double base = o.estimatedRepairTime;
        double adjT = crews > 0 ? base / sqrt(crews + 1) : base * 2.0;
        totalCH += o.customersAffected * adjT;
    }

    CrewEval eval;
    eval.totalCustomerHours = totalCH;
    eval.crewsAssigned = crewsAssigned;
    return eval;
}

// ============================================================================
// CREW DISPATCHING WITH HOSPITALS (Greedy - marginal benefit + hospital weight)
// ============================================================================

CrewEval evaluateInterruptionsWithHospitals(TicketDatabase &ticketDB,
                                            SurgeonDatabase &surgeonDB,
                                            int totalCrews, bool verbose)
{
    if (verbose)
    {
        cout << "\n========================================\n";
        cout << "CREW DISPATCHING + HOSPITALS (Greedy)\n";
        cout << "Available Crews: " << totalCrews << "\n";
        cout << "========================================\n";
    }
    struct ExtOutage
    {
        string substation, hospital;
        double estRepair;
        int customers;
        double hospCap, teamEff;
    };
    vector<ExtOutage> outages;
    for (const auto &sub : SUBSTATION_DATA)
    {
        ExtOutage o;
        o.substation = sub.name;
        o.customers = sub.customersInterrupted;
        o.hospital = "";
        for (const auto &[h, s] : HOSPITAL_SUBSTATION)
        {
            if (s == sub.name)
            {
                o.hospital = h;
                break;
            }
        }
        Hospital *h = surgeonDB.getHospitalForSubstation(sub.name);
        o.hospCap = h ? max(0.0, h->backupCapacity) : 10.0;
        o.teamEff = h && h->getTotalPointsPerHour() > 0 ? h->getTotalPointsPerHour() : 1.0;
        auto tickets = ticketDB.getTicketsForSubstation(sub.name);
        double sum = 0;
        int cnt = 0;
        for (const auto *t : tickets)
        {
            double d = t->getRepairDuration();
            if (d > 0)
            {
                sum += d;
                cnt++;
            }
        }
        o.estRepair = cnt > 0 ? sum / cnt : 4.0;
        outages.push_back(o);
    }

    map<string, int> crewsAssigned;
    for (const auto &o : outages)
        crewsAssigned[o.substation] = 0;

    auto adjT = [](double base, int crews)
    {
        return crews <= 0 ? base * 2.0 : base / sqrt((double)crews + 1.0);
    };

    for (int c = 0; c < totalCrews; c++)
    {
        string bestSub;
        double bestDelta = 0.0;
        for (int i = 0; i < (int)outages.size(); i++)
        {
            const auto &o = outages[i];
            int cur = crewsAssigned[o.substation];
            double curT = adjT(o.estRepair, cur);
            double nextT = adjT(o.estRepair, cur + 1);
            double delta = o.customers * (curT - nextT);
            double w = 1.0 + 0.1 * o.teamEff; // favor hospitals with better teams
            if (delta * w > bestDelta)
            {
                bestDelta = delta * w;
                bestSub = o.substation;
            }
        }
        if (bestSub.empty())
            break;
        crewsAssigned[bestSub]++;
    }

    double totalCH = 0.0;
    for (const auto &o : outages)
    {
        int crews = crewsAssigned[o.substation];
        totalCH += o.customers * adjT(o.estRepair, crews);
    }

    CrewEval eval;
    eval.totalCustomerHours = totalCH;
    eval.crewsAssigned = crewsAssigned;
    return eval;
}
