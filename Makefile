test:
	PYTHONPATH=src pytest -q

check:
	python -m compileall -q src scripts
