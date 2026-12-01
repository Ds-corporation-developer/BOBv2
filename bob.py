import torch
import torch.nn as nn
import re
import os

# ============================================
# 1. VOCABOLARIO (deve essere identico all'addestramento)
# ============================================
vocab_list = [
    "ciao", "buongiorno", "salve", "grazie", "prego",
    "più", "meno", "per", "volte", "quanto",
    "come", "stai", "bene", "male", "oggi",
    "aiuto", "per favore", "scusa"
]
word_to_idx = {w: i for i, w in enumerate(vocab_list)}
N_WORDS = len(vocab_list)

# ============================================
# 2. ARCHITETTURA DELLA RETE (~500 parametri)
# ============================================
class BOB_v2(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(24, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 6)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ============================================
# 3. TRASFORMA IL TESTO IN NUMERI
# ============================================
def testo_a_vettore(testo):
    testo = testo.lower()
    parole = [0] * N_WORDS
    for parola, idx in word_to_idx.items():
        if parola in testo:
            parole[idx] = 1

    numeri = re.findall(r'\d+', testo)
    n1 = float(numeri[0]) / 100.0 if len(numeri) > 0 else 0.0
    n2 = float(numeri[1]) / 100.0 if len(numeri) > 1 else 0.0

    op = [0, 0, 0]
    if "più" in testo or "+" in testo:
        op = [1, 0, 0]
    elif "meno" in testo or "-" in testo:
        op = [0, 1, 0]
    elif "per" in testo or "volte" in testo or "*" in testo or "x" in testo:
        op = [0, 0, 1]

    extra = [1.0 if "?" in testo else 0.0]
    x = parole + [n1, n2] + op + extra
    return x, n1 * 100, n2 * 100, op

# ============================================
# 4. CARICA IL MODELLO
# ============================================
MODELLO_FILE = 'BOBv2.pth'

if not os.path.exists(MODELLO_FILE):
    print(f"❌ Errore: non trovo il file '{MODELLO_FILE}'.")
    print("Scaricalo prima con: wget https://github.com/Ds-corporation-developer/BOBv2/raw/main/BOBv2.pth")
    exit(1)

model = BOB_v2()
model.load_state_dict(torch.load(MODELLO_FILE, weights_only=True))
model.eval()

# ============================================
# 5. FUNZIONE DI RISPOSTA
# ============================================
def rispondi(testo_utente):
    feat, n1_reale, n2_reale, op = testo_a_vettore(testo_utente)
    x = torch.tensor([feat], dtype=torch.float32)

    with torch.no_grad():
        out = model(x)
        intenzione = torch.argmax(out, dim=1).item()

    if intenzione == 0:
        return "Ciao! Come posso aiutarti oggi?"
    elif intenzione == 1:
        return "Prego! Di nulla. A presto!"
    elif intenzione == 2:   # addizione
        return f"Il risultato è {n1_reale + n2_reale}"
    elif intenzione == 3:   # sottrazione
        return f"Il risultato è {n1_reale - n2_reale}"
    elif intenzione == 4:   # moltiplicazione
        return f"Il risultato è {n1_reale * n2_reale}"
    else:
        return "Non sono sicuro di aver capito. Prova con 'ciao', 'grazie' o 'quanto fa X più Y'"

# ============================================
# 6. CHAT INTERATTIVA
# ============================================
print("=== BOB v2 è pronto! ===")
print("Scrivi qualcosa (digita 'esci' per uscire).\n")

while True:
    try:
        msg = input("Tu: ")
        if msg.lower() in ["esci", "exit", "quit", "stop"]:
            print("BOB: Ciao! A presto.")
            break
        print("BOB:", rispondi(msg) + "\n")
    except EOFError:
        break
