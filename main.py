import warnings
warnings.filterwarnings("ignore")  # Suppress warnings like FutureWarning

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Load dataset silently
df = pd.read_csv("chembl_egfr_dataset.csv")

def smiles_to_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    else:
        return np.zeros(2048)

X = np.array([np.array(smiles_to_fingerprint(s)) for s in df['smiles']])
y = df['label'].values

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42, stratify=y_res)

model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

# Now only the user input and prediction loop

while True:
    new_smiles = input("\nEnter a drug SMILES string (or 'exit' to quit): ").strip()
    if new_smiles.lower() == 'exit':
        break

    mol = Chem.MolFromSmiles(new_smiles)
    if mol is None:
        print("Invalid SMILES! Please enter a valid SMILES string.")
        continue

    new_fp = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)).reshape(1, -1)
    prediction = model.predict(new_fp)
    print("Predicted interaction with EGFR:", "YES ✅" if prediction[0] == 1 else "NO ❌")
