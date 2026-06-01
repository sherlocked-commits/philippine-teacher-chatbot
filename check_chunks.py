import json

with open("data/all_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Total chunks: {len(chunks)}")

print("\n--- Sample PPST chunk ---")
ppst = [c for c in chunks if c["source"] == "ppst"]
print(ppst[10]["content"])

print("\n--- Sample Magna Carta chunk ---")
mc = [c for c in chunks if c["source"] == "magna_carta"]
print(mc[5]["content"])