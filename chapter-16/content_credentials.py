"""Section 16.2: the idea behind Content Credentials (C2PA) in miniature. A signed record travels with a file and says how the file was made.
This is a teaching model, not the C2PA format. Needs cryptography; instant.     python content_credentials.py"""
import copy, hashlib, json
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.exceptions import InvalidSignature
bank, stranger = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate(); TRUSTED = {"bank studio": bank.public_key()}
canon = lambda d: json.dumps(d, sort_keys=True).encode()
def attach(content, signer, key, actions, parent=None):
    claim = {"sha256": hashlib.sha256(content).hexdigest(), "signer": signer, "actions": actions, "parent": hashlib.sha256(canon(parent)).hexdigest() if parent else None}
    return {"claim": claim, "signature": key.sign(canon(claim)).hex()}
def verify(content, record):
    if record is None: return "no record: we know nothing"
    c = record["claim"]
    if c["signer"] not in TRUSTED: return "signer unknown"
    try: TRUSTED[c["signer"]].verify(bytes.fromhex(record["signature"]), canon(c))
    except InvalidSignature: return "INVALID: the record was changed or forged"
    if hashlib.sha256(content).hexdigest() != c["sha256"]: return "INVALID: the content was changed"
    return "valid: " + ", then ".join(c["actions"])
picture = bytes(range(256)) * 40; r1 = attach(picture, "bank studio", bank, ["created by a generative model"]); smaller = picture[::2]
r2 = attach(smaller, "bank studio", bank, r1["claim"]["actions"] + ["resized"], r1); lie = copy.deepcopy(r1); lie["claim"]["actions"] = ["photographed with a camera"]
tests = {"the original": (picture, r1), "resized by the studio, new record": (smaller, r2), "one byte changed": (b"\x01" + picture[1:], r1), "record says: photographed": (picture, lie),
         "signed by a stranger as the bank": (picture, attach(picture, "bank studio", stranger, ["photographed with a camera"])), "sent through a chat app, record lost": (picture, None),
         "a false statement, honestly signed": (picture, attach(picture, "bank studio", bank, ["photographed with a camera"]))}
out = {k: verify(*v) for k, v in tests.items()}
for k, v in out.items(): print(f"{k:38s} {v}")
json.dump(out, open("content_credentials.json", "w"), indent=1)
