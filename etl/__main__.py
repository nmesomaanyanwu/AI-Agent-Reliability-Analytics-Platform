"""Entry point: python3 -m etl.benchmark"""
from etl.benchmark import run_benchmark, print_benchmark_report

if __name__ == "__main__":
    result = run_benchmark()
    print_benchmark_report(result)
