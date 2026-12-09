set -e
cd /home/claude/flood
rm -rf out && python3 compose.py /home/claude/flood/out
python3 evaluate_video.py --video out/flood_test_clean.mp4 --labels out/labels.json --weights /home/claude/ext/rakshak-ml/runs/visdrone_cpu4/weights/selected.pt --name finetuned --step 6 --out out/eval --save-frames > /tmp/ev_ft.log 2>&1 &
python3 evaluate_video.py --video out/flood_test_clean.mp4 --labels out/labels.json --weights /home/claude/ext/rakshak-ml/yolo26n.pt --name stock --step 6 --out out/eval > /tmp/ev_st.log 2>&1
wait
python3 render_results.py > /tmp/rr.log 2>&1
cd /home/claude/ext/rakshak-ml && python3 -m rakshak_ml.evaluate --weights runs/visdrone_cpu4/weights/selected.pt --frames /home/claude/flood/out/eval/test_frames --out /home/claude/flood/out/eval_rakshak > /tmp/ev_rk.log 2>&1
echo ALLDONE
