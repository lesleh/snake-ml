.PHONY: install train watch evaluate export clean

install:
	pip install -e .

train:
	train

watch:
	watch

evaluate:
	evaluate -n 100

export:
	python scripts/export_onnx.py

clean:
	rm -rf checkpoints/*.pt
