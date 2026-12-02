"""Run quantitative cross-fold XAI evaluation; no illustrative examples."""
from evaluate_xai import wdbc, busi, summarize

if __name__ == "__main__":
    wdbc()
    busi()
    summarize()
