# Coremail Optional Local Connector

Read-only optional mail connector for SparkACEHarness's local Knowledge Library.
Keeping proprietary mail client parsers (`Coremail` `.edbx2` + `zstandard`) in this standalone connector keeps the core SparkACEHarness package lightweight and dependency-free while preserving full local Coremail account and logical-folder discovery for enterprise users who need it.

## Enable Locally

1. Install the optional `zstandard` dependency into the Python environment used by SparkACEHarness (or a dedicated virtualenv):

```bash
pip install -r examples/coremail-connector/requirements.txt
```

2. Copy this folder into your SparkACEHarness connectors directory:

```bash
mkdir -p ~/.sparkaceharness/connectors
cp -R examples/coremail-connector ~/.sparkaceharness/connectors/coremail
```

3. Restart SparkACEHarness and open **本地知识库 → 邮件**, where Coremail accounts and logical folders will be discovered automatically in read-only mode.
