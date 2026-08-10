python -m src.preprocess.windowing --in_dir data/raw --out_dir data/windows
python -m src.teacher.extract_targets --windows_dir data/windows