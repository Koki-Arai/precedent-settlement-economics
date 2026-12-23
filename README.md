# Precedent, Settlement and the Use of Economics in Court: replication code

This repository contains the code that reproduces the numerical results reported in Sections 5 to 7 of

> Koki Arai, "Precedent, Settlement and the Use of Economics in Court: A Model and the Case of Japan".

## Contents

- `replication.py`: computes and prints every number reported in Sections 5 to 7 (thresholds, steady states, comparative statics, the simulations across random courts, the abolition of administrative hearings, the evidentiary gate, start-up policies and the planner's problem), and the uniqueness check described in Appendix A.
- `expected_output.txt`: the output of `replication.py` on the author's machine.
- `requirements.txt`: the Python packages the script needs.

## How to run

```
pip install -r requirements.txt
python replication.py
```

The script uses fixed random seeds, so the output should match `expected_output.txt`. It was run with Python 3.13, NumPy 2.5 and SciPy 1.18, and takes under a minute on an ordinary laptop.

## Data

The judgments analysed in Appendix B of the article were collected in August 2026 from the website of the Supreme Court of Japan (https://www.courts.go.jp). They are public documents and are not redistributed here.

## Contact

Koki Arai, Faculty of Business Studies, Kyoritsu Women's University, Tokyo. koki.arai@nifty.ne.jp
