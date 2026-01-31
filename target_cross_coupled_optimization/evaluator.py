"""
Evaluator for the ESE 224 Power Grid optimization example.

This evaluator handles C++ code:
1. Copies the candidate initial_program.cpp to the target directory
2. Compiles it with main.cpp and support.hpp
3. Runs the executable with --eval flag
4. Parses the JSON output and returns metrics
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvaluationResult:
    metrics: dict[str, float | str]
    artifacts: dict[str, str] | None = None


# Directory containing the support files (main.cpp, support.hpp, etc.)
TARGET_DIR = Path(__file__).parent.resolve()


def compile_program(program_path: str, work_dir: Path) -> tuple[bool, str, str]:
    """
    Compile the C++ program.
    
    Args:
        program_path: Path to the candidate initial_program.cpp
        work_dir: Working directory with all source files
        
    Returns:
        (success, executable_path, error_message)
    """
    executable = work_dir / "powergrid_eval"
    
    # Copy the candidate initial_program.cpp to work_dir
    shutil.copy(program_path, work_dir / "initial_program.cpp")
    
    # Compile command
    cmd = [
        "g++", "-std=c++17", "-O2",
        str(work_dir / "initial_program.cpp"),
        str(work_dir / "main.cpp"),
        "-o", str(executable)
    ]
    
    try:
        result = subprocess.run(
            cmd,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode != 0:
            return False, "", f"Compilation failed:\n{result.stderr}"
        
        return True, str(executable), ""
        
    except subprocess.TimeoutExpired:
        return False, "", "Compilation timed out after 60 seconds"
    except Exception as e:
        return False, "", f"Compilation error: {str(e)}"


def run_evaluation(executable: str, work_dir: Path, timeout_seconds: int = 30) -> tuple[bool, dict, str]:
    """
    Run the compiled executable in eval mode.
    
    Args:
        executable: Path to compiled executable
        work_dir: Working directory with data files
        timeout_seconds: Maximum execution time
        
    Returns:
        (success, result_dict, error_message)
    """
    cmd = [
        executable,
        "--eval",
        "--tickets", str(work_dir / "tickets"),
        "--hospital", str(work_dir / "HospitalDatabase_V1.1.csv"),
        "--outage-hours", "5.0",
        "--crews", "3"
    ]
    
    try:
        result = subprocess.run(
            cmd,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=timeout_seconds
        )
        
        if result.returncode != 0:
            return False, {}, f"Execution failed with code {result.returncode}:\n{result.stderr}"
        
        # Parse JSON output
        output = result.stdout.strip()
        if not output:
            return False, {}, "No output from program"
            
        try:
            data = json.loads(output)
            return True, data, ""
        except json.JSONDecodeError as e:
            return False, {}, f"Failed to parse JSON output: {e}\nOutput was: {output}"
            
    except subprocess.TimeoutExpired:
        return False, {}, f"Execution timed out after {timeout_seconds} seconds"
    except Exception as e:
        return False, {}, f"Execution error: {str(e)}"


def calculate_scores(data: dict) -> dict:
    """
    Calculate evaluation scores from the program output.
    
    The optimization goals are:
    - Maximize power.total_points (surgery points during outage)
    - Minimize crew.customer_hours (customer interruption time)
    
    Returns normalized scores where higher is better.
    """
    # Extract values with defaults
    power = data.get("power", {})
    crew = data.get("crew", {})
    
    total_points = float(power.get("total_points", 0))
    energy_used = float(power.get("energy_used", 0))
    surgeries_scheduled = int(power.get("surgeries_scheduled", 0))
    
    customer_hours = float(crew.get("customer_hours", 1e9))  # Lower is better
    
    # Baseline values (from initial greedy algorithm)
    BASELINE_POINTS = 389.0
    BASELINE_CUSTOMER_HOURS = 414334.0
    
    # Calculate normalized scores (higher is better)
    # Points score: ratio to baseline, capped at reasonable range
    points_score = min(2.0, total_points / max(1.0, BASELINE_POINTS))
    
    # Customer hours score: inverse ratio (lower customer hours = higher score)
    # Score of 1.0 means matching baseline, higher means improvement
    if customer_hours > 0:
        customer_score = BASELINE_CUSTOMER_HOURS / customer_hours
        customer_score = min(2.0, customer_score)  # Cap at 2x improvement
    else:
        customer_score = 0.0
    
    # Efficiency: points per hour of energy used
    if energy_used > 0:
        efficiency = total_points / energy_used
        efficiency_score = min(2.0, efficiency / 8.0)  # Normalize around ~8 pts/hr
    else:
        efficiency_score = 0.0
    
    # Combined score (weighted average)
    # Prioritize customer hours reduction (40%) and points (40%), efficiency (20%)
    combined_score = 0.40 * points_score + 0.40 * customer_score + 0.20 * efficiency_score
    
    return {
        "points_score": points_score,
        "customer_score": customer_score,
        "efficiency_score": efficiency_score,
        "combined_score": combined_score,
        "total_points": total_points,
        "customer_hours": customer_hours,
        "surgeries_scheduled": surgeries_scheduled,
    }


def setup_work_directory() -> Path:
    """
    Create a temporary working directory with all necessary files.
    """
    work_dir = Path(tempfile.mkdtemp(prefix="powergrid_eval_"))
    
    # Copy support files
    for filename in ["main.cpp", "support.hpp", "initial_program.h", 
                     "HospitalDatabase_V1.1.csv"]:
        src = TARGET_DIR / filename
        if src.exists():
            shutil.copy(src, work_dir / filename)
    
    # Copy tickets directory
    tickets_src = TARGET_DIR / "tickets"
    if tickets_src.exists():
        shutil.copytree(tickets_src, work_dir / "tickets")
    
    return work_dir


def cleanup_work_directory(work_dir: Path):
    """Remove the temporary working directory."""
    try:
        shutil.rmtree(work_dir)
    except Exception:
        pass


def evaluate(program_path: str) -> EvaluationResult:
    """
    Evaluate the C++ program.
    
    Args:
        program_path: Path to the candidate initial_program.cpp
        
    Returns:
        EvaluationResult with metrics and artifacts
    """
    work_dir = None
    
    try:
        # Setup working directory
        work_dir = setup_work_directory()
        
        # Compile
        start_compile = time.time()
        success, executable, error = compile_program(program_path, work_dir)
        compile_time = time.time() - start_compile
        
        if not success:
            return EvaluationResult(
                metrics={
                    "points_score": 0.0,
                    "customer_score": 0.0,
                    "efficiency_score": 0.0,
                    "combined_score": 0.0,
                    "compiles": 0.0,
                    "error": error,
                },
                artifacts={
                    "error_type": "CompilationError",
                    "error_message": error,
                    "suggestion": "Check for syntax errors, missing includes, or type mismatches",
                }
            )
        
        # Run evaluation
        start_run = time.time()
        success, data, error = run_evaluation(executable, work_dir)
        run_time = time.time() - start_run
        
        if not success:
            return EvaluationResult(
                metrics={
                    "points_score": 0.0,
                    "customer_score": 0.0,
                    "efficiency_score": 0.0,
                    "combined_score": 0.0,
                    "compiles": 1.0,
                    "runs": 0.0,
                    "error": error,
                },
                artifacts={
                    "error_type": "RuntimeError",
                    "error_message": error,
                    "suggestion": "Check for runtime errors, infinite loops, or crashes",
                }
            )
        
        # Calculate scores
        scores = calculate_scores(data)
        
        # Add metadata
        scores["compiles"] = 1.0
        scores["runs"] = 1.0
        scores["compile_time"] = compile_time
        scores["run_time"] = run_time
        
        artifacts = {
            "power_results": f"Points: {scores['total_points']:.2f}, Surgeries: {scores['surgeries_scheduled']}",
            "crew_results": f"Customer-hours: {scores['customer_hours']:.2f}",
            "timing": f"Compile: {compile_time:.2f}s, Run: {run_time:.2f}s",
            "raw_output": json.dumps(data, indent=2),
        }
        
        return EvaluationResult(metrics=scores, artifacts=artifacts)
        
    except Exception as e:
        traceback.print_exc()
        return EvaluationResult(
            metrics={
                "points_score": 0.0,
                "customer_score": 0.0,
                "efficiency_score": 0.0,
                "combined_score": 0.0,
                "error": str(e),
            },
            artifacts={
                "error_type": type(e).__name__,
                "error_message": str(e),
                "full_traceback": traceback.format_exc(),
            }
        )
    finally:
        if work_dir:
            cleanup_work_directory(work_dir)


def evaluate_stage1(program_path: str) -> EvaluationResult:
    """
    Stage 1: Quick validation - just check if code compiles.
    """
    work_dir = None
    
    try:
        work_dir = setup_work_directory()
        
        success, executable, error = compile_program(program_path, work_dir)
        
        if not success:
            return EvaluationResult(
                metrics={
                    "compiles": 0.0,
                    "combined_score": 0.0,
                    "error": error,
                },
                artifacts={
                    "error_type": "CompilationError",
                    "error_message": error,
                }
            )
        
        # Quick run to verify it doesn't crash immediately
        success, data, error = run_evaluation(executable, work_dir, timeout_seconds=10)
        
        if not success:
            return EvaluationResult(
                metrics={
                    "compiles": 1.0,
                    "runs": 0.0,
                    "combined_score": 0.1,  # Partial credit for compiling
                    "error": error,
                },
                artifacts={
                    "error_type": "RuntimeError",
                    "error_message": error,
                }
            )
        
        # Calculate preliminary score
        scores = calculate_scores(data)
        
        return EvaluationResult(
            metrics={
                "compiles": 1.0,
                "runs": 1.0,
                "combined_score": scores["combined_score"],
            },
            artifacts={
                "stage1_result": f"Compilation and quick run successful",
            }
        )
        
    except Exception as e:
        return EvaluationResult(
            metrics={
                "compiles": 0.0,
                "combined_score": 0.0,
                "error": str(e),
            },
            artifacts={
                "error_type": type(e).__name__,
                "error_message": str(e),
            }
        )
    finally:
        if work_dir:
            cleanup_work_directory(work_dir)


def evaluate_stage2(program_path: str) -> EvaluationResult:
    """
    Stage 2: Full evaluation.
    """
    return evaluate(program_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluator.py <program_path>")
        sys.exit(1)
    
    result = evaluate(sys.argv[1])
    
    # Print score in format expected by convergecode (regex extraction)
    combined_score = result.metrics.get("combined_score", 0.0)
    print(f"SCORE: {combined_score}")
    print(f"AVERAGESCORE: {combined_score}")
    
    # Also print detailed metrics
    print(f"Metrics: {json.dumps(result.metrics, indent=2)}")
    if result.artifacts:
        print(f"Artifacts: {json.dumps(result.artifacts, indent=2)}")
