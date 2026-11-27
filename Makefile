.PHONY: all preprocess images train_clf train_activity debug videos app clean \
        train_dual_cnn extract_cnn_feats train_multimodal multimodal_all

all: preprocess images train_clf train_activity debug

# ── Multimodal pipeline (CNN two heads + BiLSTM image attention) ──────────────
multimodal_all: train_dual_cnn extract_cnn_feats train_multimodal

preprocess:
	python scripts/01_load_and_preprocess.py

images:
	python scripts/02_generate_images.py --max_windows 0 --workers 4

images_test:
	python scripts/02_generate_images.py --max_windows 100 --workers 4

train_clf:
	nohup python scripts/03_train_classifier.py > logs/classifier.log 2>&1 &
	@echo "Classifier training started in background. Check: tail -f logs/classifier.log"

train_activity:
	nohup python scripts/04_activity_recognition.py > logs/activity.log 2>&1 &
	@echo "Activity training started in background. Check: tail -f logs/activity.log"

train_dual_cnn:
	nohup python scripts/03b_train_dual_head_cnn.py > logs/dual_cnn.log 2>&1 &
	@echo "Dual-head CNN training started. Check: tail -f logs/dual_cnn.log"

extract_cnn_feats:
	python scripts/02b_extract_cnn_features.py

train_multimodal:
	nohup python scripts/04b_activity_multimodal.py > logs/multimodal.log 2>&1 &
	@echo "Multimodal BiLSTM started. Check: tail -f logs/multimodal.log"

debug:
	python scripts/05_run_debug_analysis.py \
		--checkpoint outputs/checkpoints/infield_resnet/best_model.pth

videos:
	python scripts/06_generate_activity_video.py

app:
	streamlit run streamlit_app/app.py --server.port 8501

clean:
	rm -rf outputs/plots/* outputs/metrics/* outputs/checkpoints/*
	rm -rf data/processed/df_full.pkl data/processed/activity_features.csv
	@echo "Cleaned outputs and processed data (kept raw data and images)"

clean_images:
	rm -rf data/images/*.png data/images/labels.csv
	@echo "Cleaned generated images"

logs:
	@echo "=== Classifier log ===" && tail -20 logs/classifier.log 2>/dev/null || echo "(not started)"
	@echo "=== Activity log ===" && tail -20 logs/activity.log 2>/dev/null || echo "(not started)"
	@echo "=== Dual CNN log ===" && tail -20 logs/dual_cnn.log 2>/dev/null || echo "(not started)"
	@echo "=== Multimodal log ===" && tail -20 logs/multimodal.log 2>/dev/null || echo "(not started)"
