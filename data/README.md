# Engine data

`nnue/` contains the production model weights and release metadata.
Use the [NNUE documentation](nnue/README.md) to verify the runtime model.

Keep local training inputs, provenance records, and generated inventories in
ignored paths (`data/CATALOG.md`, `data/dataset_index.json`, `artifacts/private/`)
or private storage. The [training data contract](../docs/training-data.md)
specifies the input format. The [script catalog](../docs/scripts.md) lists the
tools for preparation and validation.
