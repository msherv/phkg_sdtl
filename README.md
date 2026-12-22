# PHKG-SDTL

Code for distributed ICU readmission prediction using patient-hospital knowledge graphs and sequential models. The runner supports federated and local training, plus a centralized baseline.

## Run

Provide a block pickle with the expected eICU data format:

```bash
python run_readmission_dist.py --blocks /path/to/blocks.pkl
```

Use `--help` to see available options. Results are written to `results/` by default.
