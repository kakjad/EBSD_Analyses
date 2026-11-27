import pandas as pd

ANG_COLUMNS = ["phi1", "PHI","phi2","x","y","IQ","CI", "Phase", "SEM","fit"]

def read_ang(path):
    data = pd.read_csv(path, sep=r"\s+",comment="#", header=None, names=ANG_COLUMNS)
    return data