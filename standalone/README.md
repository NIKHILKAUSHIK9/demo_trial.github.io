# StarNest: single codes

Every file here is one processing step that needs nothing else of StarNest. Copy it, install the packages named at its top, run it:

```bash
python membership.py UPK_185_DR4_raw.csv --distance 546
python mass_function.py my_masses.csv --min-mass 0.5
python <file>.py --help
```

Your values: options in the terminal, or the block RUN SETTINGS at the top of the file. The full guide is section 5 of the main README.
The files are generated from `starnest/` by `python tools/build_standalone.py`.
