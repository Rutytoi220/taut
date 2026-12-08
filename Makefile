PY ?= .venv/bin/python
UV ?= uv

.PHONY: venv native test bench serve send clean

venv:
	$(UV) venv --python 3.14 .venv
	$(UV) pip install --python $(PY) -r requirements.txt maturin

native:            ## build + install the Rust backend (bit-identical to Python)
	cd native && ../$(PY) -m maturin build --release -o dist -q && \
	  $(UV) pip install --python ../$(PY) --force-reinstall dist/*.whl -q

test:
	$(PY) -m unittest discover -s tests -v

bench:
	$(PY) bench.py --payload logs --size 1000000

serve:
	$(PY) cli.py serve --bind 0.0.0.0 --port 9000 --out-dir ./received --workers 4

clean:
	rm -rf native/target native/dist __pycache__ tests/__pycache__
