"""Section 12.2: a tool that acts must be safe to repeat. The network loses 5 per cent of the replies; the agent then tries again. Seconds."""
import random, uuid
class Bank:
    def __init__(self): self.paid, self.seen = [], {}
    def pay(self, invoice, amount, key=None):
        if key and key in self.seen: return self.seen[key]          # the same request again: return the first answer, do nothing
        self.paid.append((invoice, amount)); receipt = f"R{len(self.paid)}"
        if key: self.seen[key] = receipt
        return receipt
def agent_pays(bank, invoice, amount, rng, use_key):
    key = str(uuid.UUID(int=rng.getrandbits(128))) if use_key else None   # one key for the INTENTION, kept across retries
    for _ in range(5):
        receipt = bank.pay(invoice, amount, key)
        if rng.random() > 0.05: return receipt                       # reply arrived; otherwise a timeout, although the money has moved
for use_key in (False, True):
    rng, bank = random.Random(0), Bank()
    for i in range(30_000): agent_pays(bank, f"INV-{i}", 100, rng, use_key)
    print(f"{'with' if use_key else 'without'} an idempotency key: 30,000 invoices, {len(bank.paid):,} payments, {len(bank.paid) - 30_000:,} made twice")
