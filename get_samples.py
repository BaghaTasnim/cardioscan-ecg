import subprocess, pandas as pd
def get(f):
    subprocess.run(["curl.exe", "-fL", "--retry", "20", "--retry-all-errors", "-C", "-", "--create-dirs",
        "-o", "samples/" + f, "https://physionet.org/files/ptb-xl/1.0.3/" + f], check=True)
get("ptbxl_database.csv")
get("scp_statements.csv")
df = pd.read_csv("samples/ptbxl_database.csv")
s = pd.read_csv("samples/scp_statements.csv", index_col=0)
sup = s[s.diagnostic == 1].diagnostic_class.to_dict()
df["y"] = df.scp_codes.map(lambda c: {sup[k] for k in eval(c) if k in sup})
for c in ["NORM", "MI"]:
    f = df[(df.strat_fold == 10) & (df.y == {c})].filename_hr.iloc[0]
    get(f + ".hea")
    get(f + ".dat")
    print(c, f)
