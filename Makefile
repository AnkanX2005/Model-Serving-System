.PHONY: install train export quantize benchmark run run-fast test loadtest drift-demo docker-build up down

install:        ## install all dependencies
	pip install -r requirements-dev.txt

train:          ## train the model + reference data
	python -m scripts.train_model

export:         ## convert to ONNX (with parity check)
	python -m scripts.export_onnx

quantize:       ## int8 quantization (only useful for --model-type mlp)
	python -m scripts.quantize_onnx

benchmark:      ## raw model speed per backend / batch size
	python -m scripts.benchmark

run:            ## baseline server: sklearn backend
	MODEL_BACKEND=sklearn uvicorn app.main:app --port 8000

run-fast:       ## optimized server: ONNX + micro-batching
	MODEL_BACKEND=onnx uvicorn app.main:app --port 8000

test:
	python -m pytest -q

loadtest:       ## needs a running server on :8000
	mkdir -p results && locust -f loadtests/locustfile.py --headless -u 50 -r 50 -t 20s \
	  --host http://localhost:8000 --csv results/run

drift-demo:     ## needs a running server on :8000
	python -m scripts.simulate_drift --shift 3

docker-build:
	docker build -t model-serving:1.0.0 .

up:
	docker compose up --build

down:
	docker compose down
