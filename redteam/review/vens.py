import json,os
src=["checkpoints/alignn_filter","hardening/runs/alignn_seed1","checkpoints/alignn_seed7"]
out="checkpoints/ens3_s42_s1_s7"; os.makedirs(out,exist_ok=True)
for f in ["train_pool_predictions.json","test_pool_predictions.json"]:
    ds=[json.load(open(f"{s}/{f}"))["predicted_ehull_eV_atom"] for s in src]
    json.dump({"predicted_ehull_eV_atom":{k:sum(d[k] for d in ds)/len(ds) for k in ds[0]}},open(f"{out}/{f}","w"))
print("ensemble written")
