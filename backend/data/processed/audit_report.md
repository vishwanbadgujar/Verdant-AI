# VERDANT AI — PlantVillage MVP-15 Dataset Audit Report

- **Dataset path:** `backend/data/raw/plantvillage/raw/color`
- **Selected classes:** 15 (ignored 23 non-MVP classes)
- **Random seed:** `42`
- **Target split ratios:** train `70%` / val `15%` / test `15%`
- **Cross-split duplicate leakage check:** PASSED (0 shared SHA-256 hashes)
- **Model-ready SHA-256 uniqueness check:** PASSED (every hash appears exactly once)

## Original Audit Totals (Raw Dataset Unmodified)

| Metric | Count |
| --- | ---: |
| Files scanned (MVP classes) | 22,787 |
| Valid readable images | 22,787 |
| Unique SHA-256 hashes | 22,773 |
| Corrupted / unreadable images | 0 |
| Unsupported format files | 0 |
| Exact duplicate groups | 14 |
| Duplicate files involved | 28 |
| Extra duplicate copies | 14 |
| Cross-class duplicate groups | 0 |

## Model-Ready Deduplicated Split Totals

| Metric | Count |
| --- | ---: |
| Excluded duplicate copies | 14 |
| Model-ready images (unique SHA-256) | 22,773 |
| Train split | 15,940 (70.00%) |
| Validation split | 3,419 (15.01%) |
| Test split | 3,414 (14.99%) |

## Format Distribution (Original Valid Images)

| Format | Count |
| --- | ---: |
| JPEG | 22,786 |
| PNG | 1 |

## Crop Totals

| Crop | Original Valid | Model-Ready Unique |
| --- | ---: | ---: |
| Pepper bell | 2,475 | 2,475 |
| Potato | 2,152 | 2,152 |
| Tomato | 18,160 | 18,146 |

## Class Distribution & Model-Ready Split Breakdown

| # | Class | Raw Valid | Dup Files | Excluded Dups | Model-Ready | Train | Val | Test | Corrupted | Unsupported |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `Pepper,_bell___Bacterial_spot` | 997 | 0 | 0 | 997 | 698 (70.0%) | 150 (15.1%) | 149 (14.9%) | 0 | 0 |
| 1 | `Pepper,_bell___healthy` | 1,478 | 0 | 0 | 1,478 | 1,034 (70.0%) | 222 (15.0%) | 222 (15.0%) | 0 | 0 |
| 2 | `Potato___Early_blight` | 1,000 | 0 | 0 | 1,000 | 700 (70.0%) | 150 (15.0%) | 150 (15.0%) | 0 | 0 |
| 3 | `Potato___Late_blight` | 1,000 | 0 | 0 | 1,000 | 700 (70.0%) | 150 (15.0%) | 150 (15.0%) | 0 | 0 |
| 4 | `Potato___healthy` | 152 | 0 | 0 | 152 | 106 (69.7%) | 23 (15.1%) | 23 (15.1%) | 0 | 0 |
| 5 | `Tomato___Bacterial_spot` | 2,127 | 0 | 0 | 2,127 | 1,489 (70.0%) | 319 (15.0%) | 319 (15.0%) | 0 | 0 |
| 6 | `Tomato___Early_blight` | 1,000 | 0 | 0 | 1,000 | 700 (70.0%) | 150 (15.0%) | 150 (15.0%) | 0 | 0 |
| 7 | `Tomato___Late_blight` | 1,909 | 16 | 8 | 1,901 | 1,331 (70.0%) | 285 (15.0%) | 285 (15.0%) | 0 | 0 |
| 8 | `Tomato___Leaf_Mold` | 952 | 0 | 0 | 952 | 666 (70.0%) | 143 (15.0%) | 143 (15.0%) | 0 | 0 |
| 9 | `Tomato___Septoria_leaf_spot` | 1,771 | 0 | 0 | 1,771 | 1,240 (70.0%) | 266 (15.0%) | 265 (15.0%) | 0 | 0 |
| 10 | `Tomato___Spider_mites Two-spotted_spider_mite` | 1,676 | 0 | 0 | 1,676 | 1,173 (70.0%) | 252 (15.0%) | 251 (15.0%) | 0 | 0 |
| 11 | `Tomato___Target_Spot` | 1,404 | 0 | 0 | 1,404 | 983 (70.0%) | 211 (15.0%) | 210 (15.0%) | 0 | 0 |
| 12 | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 5,357 | 0 | 0 | 5,357 | 3,750 (70.0%) | 804 (15.0%) | 803 (15.0%) | 0 | 0 |
| 13 | `Tomato___Tomato_mosaic_virus` | 373 | 0 | 0 | 373 | 261 (70.0%) | 56 (15.0%) | 56 (15.0%) | 0 | 0 |
| 14 | `Tomato___healthy` | 1,591 | 12 | 6 | 1,585 | 1,109 (70.0%) | 238 (15.0%) | 238 (15.0%) | 0 | 0 |

## Corrupted & Unsupported Files

None detected.

## Exact Duplicate Groups (SHA-256)

Detected **14** exact duplicate groups (**0** cross-class). One representative per group is retained for model-ready splits; **14** additional copies are excluded.

| SHA-256 (prefix) | Count | Cross-Class | Classes | Paths |
| --- | ---: | --- | --- | --- |
| `12852b3616bc` | 2 | No | `Tomato___healthy` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/488feb1c-4b9f-44e7-8aa6-4103a9601f5f___GH_HL Leaf 434.JPG`<br>`backend/data/raw/plantvillage/raw/color/Tomato___healthy/a5de43e7-fc2f-4a14-a8e6-c0f2f94c84f1___GH_HL Leaf 434.JPG` |
| `2a05a74db3a2` | 2 | No | `Tomato___healthy` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/068e324c-faf6-40d6-8f83-578907f1cac5___GH_HL Leaf 466.1.JPG`<br>`backend/data/raw/plantvillage/raw/color/Tomato___healthy/34c81c57-e1fa-49dd-a49d-34fe8b2385fe___GH_HL Leaf 466.1.JPG` |
| `2aeb7479e975` | 2 | No | `Tomato___Late_blight` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/5f21282c-e2ef-4c4a-ace1-b5701fe7effc___GHLB2 Leaf 8999.JPG`<br>`backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/e5d707cd-077c-43af-bda9-6138e516ff51___GHLB2 Leaf 8999.JPG` |
| `32e9ffabaa05` | 2 | No | `Tomato___healthy` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/9662364c-aaba-45e3-b907-10792d60578c___GH_HL Leaf 220.JPG`<br>`backend/data/raw/plantvillage/raw/color/Tomato___healthy/d2ce7896-6fa4-45e6-96c5-d162da0e3e1c___GH_HL Leaf 220.JPG` |
| `375eee7b5da7` | 2 | No | `Tomato___Late_blight` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/48c55974-9fe9-4f4b-94f7-c8cd127d1e05___GHLB_PS Leaf 23.7 Day 13.jpg`<br>`backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/bd4f09bd-ee85-4ab1-bce0-8cde3fdd7f1b___GHLB_PS Leaf 23.7 Day 13.jpg` |
| `3a60a7b6f3a2` | 2 | No | `Tomato___Late_blight` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/861d8b00-57a4-46b0-b51a-09d102dbe119___GHLB_PS Leaf 24 Day 13.jpg`<br>`backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/d82b634e-9a19-497b-b698-aaf100d622a1___GHLB_PS Leaf 24 Day 13.jpg` |
| `4913a3835e69` | 2 | No | `Tomato___Late_blight` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/3fae9c64-18f0-4a67-9f97-554248bb1bed___GHLB_PS Leaf 24 Day 16.jpg`<br>`backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/5de6da85-f8c4-48c4-b463-3e6bd78884cc___GHLB_PS Leaf 24 Day 16.jpg` |
| `61f6fa6195ef` | 2 | No | `Tomato___healthy` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/1af0bfe1-4bcf-4b8b-be66-5d0953eb647e___GH_HL Leaf 482.2.JPG`<br>`backend/data/raw/plantvillage/raw/color/Tomato___healthy/cfd491d6-4af5-4728-8f0e-0d330a07174a___GH_HL Leaf 482.2.JPG` |
| `68cda8c3ceca` | 2 | No | `Tomato___healthy` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/37aad83b-7ff8-4b35-b3ed-fb8e0f54910b___GH_HL Leaf 342.1.JPG`<br>`backend/data/raw/plantvillage/raw/color/Tomato___healthy/e786ac89-29fe-47e3-b49e-b9a9ee7edd9d___GH_HL Leaf 342.1.JPG` |
| `6e1610d4e0f6` | 2 | No | `Tomato___Late_blight` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/5688ea99-c949-41d0-bbab-9cbf0ffb8bcd___GHLB2 Leaf 8677.JPG`<br>`backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/e20107e7-137f-400e-817f-5dc4c58e5d70___GHLB2 Leaf 8677.JPG` |
| `7ff8410db407` | 2 | No | `Tomato___Late_blight` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/1a69b38b-c4eb-42c4-9584-bcb14fb8db0c___GHLB2 Leaf 9011.JPG`<br>`backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/2c47b891-3c97-48f1-a2cc-5aa53d3a1148___GHLB2 Leaf 9011.JPG` |
| `90220c67ab2c` | 2 | No | `Tomato___Late_blight` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/98586693-fe1f-4ea0-8e27-4501b61cf09b___GHLB_PS Leaf 23.5 Day 13.jpg`<br>`backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/c1775bad-7c02-41fb-bb7d-f8df91d60ac3___GHLB_PS Leaf 23.5 Day 13.jpg` |
| `a05e573ae6c4` | 2 | No | `Tomato___Late_blight` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/d6e6897a-5083-4914-9903-804c5684a956___GHLB2 Leaf 102.JPG`<br>`backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/d81682aa-746b-4e07-af2b-52ebb6f4c017___GHLB2 Leaf 102.JPG` |
| `addddf5cb2a7` | 2 | No | `Tomato___healthy` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/37203047-d8ba-43f7-b31e-d496c41c569c___GH_HL Leaf 389.JPG`<br>`backend/data/raw/plantvillage/raw/color/Tomato___healthy/505465db-407b-4e0a-8110-7479dad5261c___GH_HL Leaf 389.JPG` |

## Excluded Duplicate Copies

| SHA-256 (prefix) | Excluded Copy | Retained Representative |
| --- | --- | --- |
| `7ff8410db407` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/2c47b891-3c97-48f1-a2cc-5aa53d3a1148___GHLB2 Leaf 9011.JPG` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/1a69b38b-c4eb-42c4-9584-bcb14fb8db0c___GHLB2 Leaf 9011.JPG` |
| `4913a3835e69` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/5de6da85-f8c4-48c4-b463-3e6bd78884cc___GHLB_PS Leaf 24 Day 16.jpg` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/3fae9c64-18f0-4a67-9f97-554248bb1bed___GHLB_PS Leaf 24 Day 16.jpg` |
| `375eee7b5da7` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/bd4f09bd-ee85-4ab1-bce0-8cde3fdd7f1b___GHLB_PS Leaf 23.7 Day 13.jpg` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/48c55974-9fe9-4f4b-94f7-c8cd127d1e05___GHLB_PS Leaf 23.7 Day 13.jpg` |
| `90220c67ab2c` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/c1775bad-7c02-41fb-bb7d-f8df91d60ac3___GHLB_PS Leaf 23.5 Day 13.jpg` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/98586693-fe1f-4ea0-8e27-4501b61cf09b___GHLB_PS Leaf 23.5 Day 13.jpg` |
| `a05e573ae6c4` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/d81682aa-746b-4e07-af2b-52ebb6f4c017___GHLB2 Leaf 102.JPG` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/d6e6897a-5083-4914-9903-804c5684a956___GHLB2 Leaf 102.JPG` |
| `3a60a7b6f3a2` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/d82b634e-9a19-497b-b698-aaf100d622a1___GHLB_PS Leaf 24 Day 13.jpg` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/861d8b00-57a4-46b0-b51a-09d102dbe119___GHLB_PS Leaf 24 Day 13.jpg` |
| `6e1610d4e0f6` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/e20107e7-137f-400e-817f-5dc4c58e5d70___GHLB2 Leaf 8677.JPG` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/5688ea99-c949-41d0-bbab-9cbf0ffb8bcd___GHLB2 Leaf 8677.JPG` |
| `2aeb7479e975` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/e5d707cd-077c-43af-bda9-6138e516ff51___GHLB2 Leaf 8999.JPG` | `backend/data/raw/plantvillage/raw/color/Tomato___Late_blight/5f21282c-e2ef-4c4a-ace1-b5701fe7effc___GHLB2 Leaf 8999.JPG` |
| `2a05a74db3a2` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/34c81c57-e1fa-49dd-a49d-34fe8b2385fe___GH_HL Leaf 466.1.JPG` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/068e324c-faf6-40d6-8f83-578907f1cac5___GH_HL Leaf 466.1.JPG` |
| `addddf5cb2a7` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/505465db-407b-4e0a-8110-7479dad5261c___GH_HL Leaf 389.JPG` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/37203047-d8ba-43f7-b31e-d496c41c569c___GH_HL Leaf 389.JPG` |
| `12852b3616bc` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/a5de43e7-fc2f-4a14-a8e6-c0f2f94c84f1___GH_HL Leaf 434.JPG` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/488feb1c-4b9f-44e7-8aa6-4103a9601f5f___GH_HL Leaf 434.JPG` |
| `61f6fa6195ef` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/cfd491d6-4af5-4728-8f0e-0d330a07174a___GH_HL Leaf 482.2.JPG` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/1af0bfe1-4bcf-4b8b-be66-5d0953eb647e___GH_HL Leaf 482.2.JPG` |
| `32e9ffabaa05` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/d2ce7896-6fa4-45e6-96c5-d162da0e3e1c___GH_HL Leaf 220.JPG` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/9662364c-aaba-45e3-b907-10792d60578c___GH_HL Leaf 220.JPG` |
| `68cda8c3ceca` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/e786ac89-29fe-47e3-b49e-b9a9ee7edd9d___GH_HL Leaf 342.1.JPG` | `backend/data/raw/plantvillage/raw/color/Tomato___healthy/37aad83b-7ff8-4b35-b3ed-fb8e0f54910b___GH_HL Leaf 342.1.JPG` |
