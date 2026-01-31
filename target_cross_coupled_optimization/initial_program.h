/*
 * ESE 224 - Initial Program: Optimization algorithms (GREEDY - to be evolved)
 */
#ifndef INITIAL_PROGRAM_H
#define INITIAL_PROGRAM_H

#include "support.hpp"
#include <map>
#include <string>

// Power optimization result
struct PowerEval {
    double totalPoints = 0.0;
    double totalEnergyUsed = 0.0;
    int surgeriesScheduled = 0;
    int jobsTotal = 0;
};

// Crew dispatching result
struct CrewEval {
    double totalCustomerHours = 0.0;
    map<string, int> crewsAssigned;
};

// Step 3: Power distribution to surgery teams (greedy)
PowerEval evaluatePowerDistribution(SurgeonDatabase& surgeonDB,
                                    double estimatedOutageHours,
                                    bool verbose);

// Step 4: Crew dispatching (greedy marginal benefit)
CrewEval evaluateInterruptions(TicketDatabase& ticketDB, int totalCrews, bool verbose);

// Step 4 extended: Crew dispatching with hospital priority (greedy)
CrewEval evaluateInterruptionsWithHospitals(TicketDatabase& ticketDB,
                                            SurgeonDatabase& surgeonDB,
                                            int totalCrews, bool verbose);

#endif
