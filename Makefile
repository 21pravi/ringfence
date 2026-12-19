PY ?= python3
DATA ?= data
ART ?= artifacts

.PHONY: all data features train transfer sample figures docs test app notebook release clean

all: data features train transfer sample figures notebook docs

data:
	$(PY) -m ringfence.simulate --out $(DATA)

features:
	$(PY) -m scripts.build_features --data $(DATA)

train:
	$(PY) -m ringfence.train --data $(DATA) --out $(ART) > $(ART)/train_log.json

transfer:
	$(PY) -m scripts.transfer_test --models $(ART)

sample:   # independent network bundled with the demo app (seed 7, quarter scale)
	$(PY) -m ringfence.simulate --out /tmp/rf_sample --seed 7 --scale 0.25
	mkdir -p app/sample_world
	cp /tmp/rf_sample/cdr.parquet /tmp/rf_sample/subscribers.parquet /tmp/rf_sample/daily_usage.parquet /tmp/rf_sample/cells.parquet app/sample_world/
	cp /tmp/rf_sample/labels.parquet app/sample_world/_answer_key_labels.parquet

figures:
	$(PY) scripts/make_figures.py

docs:
	$(PY) -m scripts.prepare_release --skip-data

notebook:
	$(PY) scripts/build_notebook.py --execute

test:
	$(PY) -m pytest -q tests

app:
	$(PY) -m scripts.prepare_release --skip-data && cd release/hf_space && $(PY) app.py

release:
	$(PY) -m scripts.prepare_release

clean:
	rm -rf $(DATA)/*.parquet $(ART)/* release docs/figures/*.png
