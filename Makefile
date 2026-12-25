.PHONY: data triplets train export index eval perf test serve all

data:
	python -m mofmind.data.manuals
	python -m mofmind.features.prosody
	python -m mofmind.features.tactile
	python -m mofmind.data.timeline
	python -m mofmind.features.rewards

triplets:
	python -m mofmind.features.triplets

train:
	python -m mofmind.models.trainer

export:
	python -m mofmind.models.export
	python -m mofmind.models.evaluate

index:
	python -m mofmind.rag.retriever

eval:
	python -m mofmind.agents.evaluate_agent

perf:
	python -m mofmind.core.perf_bench

test:
	pytest -v

serve:
	uvicorn mofmind.api.main:app --host 0.0.0.0 --port 8000

all: data triplets train export index eval perf test