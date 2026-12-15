# Data preparation

The two research collections are separate downloads. Preserve their licenses and original metadata.

1. [Corrected LDDoS release, 12 December 2025](https://data.mendeley.com/datasets/hgv6c8j7b7/1), DOI 10.17632/hgv6c8j7b7.1, Shiyue Na, Muyu Lin and Lin Chen, CC BY 4.0. Run python fetch_primary.py to attempt retrieval. If browser verification is requested, download from the landing page and put the eight original CSVs directly in data/raw/primary. Run python fetch_primary.py --verify before editing. The checksum list in data/primary.json comes from the publisher metadata. Do not overwrite originals. Use a separate curated root via --data.
2. [HLD-DDoSDN 2024](https://sites.google.com/view/hld-ddosdn-datasets/home), DOI 10.1371/journal.pone.0297548. Download the six TCP, UDP and ICMP high/low-rate collections. Extract labeled flow CSVs into data/raw/external, preserving rate and protocol in folder names. Do not include duplicate copies, summary tables, capture binaries or alternate preprocessed variants. Use rate and family annotations for all six groups.

The --data directory contains primary/ and external/. The loader recursively reads comma-delimited CSVs. The generated data/sample folders illustrate the expected columns. They are not public benchmark data.

## Input contract

* label may contain benign, normal, legitimate or 0 for benign and the family name for attacks. Other nonempty values default to attack, so audit the label vocabulary. Use a labels mapping for different conventions. A missing primary label may be inferred only from recognizable benign or slow-family filenames. External labels are required. Session IDs must be globally meaningful within each collection. Without session, each input file is one capture. Do not assign an ID per row.
* An optional split column in primary must use train, select, cal, threshold and test. The latter three development subsets select, cal and threshold are disjoint. With no assignments, a group search approximates 70%, 6%, 4.5%, 4.5%, 15% while preserving whole sessions. All five need both classes. Store verified source data separately from annotated copies. If a single benign file lacks independent sessions, a five-way capture study cannot be inferred from its name. Obtain capture boundaries or use configs/exploratory.yaml for a weaker contiguous within-session block experiment. Disclose this change. Never report block results as capture-isolated.
* Set verified_time only after confirming timestamp semantics, resolution, ordering and completeness. Numeric timestamp units can be s, ms, us or ns. For string dates use an explicit format when ambiguous. Timestamps must describe when features were observable. If the logged time is flow start and features are available only at completion, supply corrected availability times and independent onset annotations for operational delay studies. The bundled timing metric uses first positive flow time in each session. Split repeated attack episodes into distinct sessions for episode-level delays.
* Optional group_source uses source or Src IP to form separate windows within a capture. Splitting occurs first. Ensure enough observations remain per source. Raw source fields and timestamps never enter the neural feature vector.
* rate is low or high. Without this field paths containing high are classified as high, all others as low. Rename ambiguous headers and check feature meanings. The 23 canonical names appear in data/features.txt. Conversion factors must be verified against the extractor. Normalize time, byte, rate and flag conventions in the curated CSVs before training. units_to_s converts Flow Duration only for workload estimates. If using a reduced common feature list include Flow Duration and both packet totals. All runs must share column order. The loader stops for absent features rather than filling an entire missing column with fabricated values.

Example YAML override for a curated collection follows. Replace aliases with the headers actually found in the input.

~~~yaml
verified_time: true
time_format: "%d/%m/%Y %H:%M:%S.%f"
units_to_s: 0.000001
rename:
  Recording: session
  ObservationTime: timestamp
labels:
  NormalFlow: benign
  ClassA: http
external_schema:
  verified_time: false
  rename:
    TrafficClass: label
    Capture: session
~~~

With the above setup the primary sequence is evaluated temporally and a second detector is trained on primary pointwise records for external comparison. No persistence or delay claims apply to unordered records. The external_schema override is for parsing only. Use the same feature units and feature list in both collections.

Inspect the audit JSON for file sizes through the official checksum manifest, header mappings and missing feature names. Inspect the actual split counts, variation, missingness and class names before running expensive experiments. Exact duplicate files are rejected. Repeated flow values within a file are preserved because repetitions can be meaningful. Check near-duplicates across different releases separately. Quick mode caps unordered records at 20,000 per session and family. Temporal records retain complete sequences.
