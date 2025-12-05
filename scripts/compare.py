import cv2
import numpy as np
import json
import os
from skimage.metrics import structural_similarity as ssim
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# ===============================================================
# CONFIGURATION
# ===============================================================
VIDEO_1 = "input_videos/video1.mp4"
VIDEO_2 = "input_videos/video2.mp4"

OUTPUT_VIDEO = "outputs/difference_output.mp4"
REPORT_FILE = "outputs/analysis_report.json"
PDF_FILE = "outputs/analysis_report.pdf"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ===============================================================
# Ensure output folder exists
# ===============================================================
os.makedirs("outputs", exist_ok=True)

# ===============================================================
# PDF GENERATION FUNCTION
# ===============================================================
def create_pdf_report(json_path, pdf_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    total_frames = len(data)
    avg_ssim = sum([d["ssim_score"] for d in data]) / total_frames
    avg_motion = sum([d["motion_difference"] for d in data]) / total_frames
    diff_count = sum([1 for d in data if len(d["difference_boxes"]) > 0])

    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter

    y = height - 50

    c.setFont("Helvetica-Bold", 20)
    c.drawString(50, y, "Video Comparison Analysis Report")
    y -= 40

    c.setFont("Helvetica", 12)
    c.drawString(50, y, f"Video 1: {VIDEO_1}")
    y -= 20
    c.drawString(50, y, f"Video 2: {VIDEO_2}")
    y -= 20

    c.drawString(50, y, f"Total Frames Analyzed: {total_frames}")
    y -= 20
    c.drawString(50, y, f"Average SSim Score: {avg_ssim:.4f}")
    y -= 20
    c.drawString(50, y, f"Average Motion Difference: {avg_motion:.4f}")
    y -= 20
    c.drawString(50, y, f"Frames with Differences: {diff_count}")
    y -= 40

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "Frame Level Summary:")
    y -= 30

    c.setFont("Helvetica", 10)

    # Add first 50 frames to keep PDF size small
    for frame_info in data[:50]:
        if y < 80:
            c.showPage()
            y = height - 50

        c.drawString(
            50,
            y,
            f"Frame {frame_info['frame']}: "
            f"SSIM={frame_info['ssim_score']:.4f}, "
            f"Motion={frame_info['motion_difference']:.4f}, "
            f"Differences={len(frame_info['difference_boxes'])}",
        )
        y -= 15

    c.save()


# ===============================================================
# Load videos
# ===============================================================
cap1 = cv2.VideoCapture(VIDEO_1)
cap2 = cv2.VideoCapture(VIDEO_2)

if not cap1.isOpened():
    print(f"❌ ERROR: Cannot open {VIDEO_1}")
    exit()
if not cap2.isOpened():
    print(f"❌ ERROR: Cannot open {VIDEO_2}")
    exit()

fps = int(cap1.get(cv2.CAP_PROP_FPS))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
output_video = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (FRAME_WIDTH * 2, FRAME_HEIGHT))

analysis = []
frame_index = 0

print("\n==============================")
print("   VIDEO COMPARISON STARTED")
print("==============================\n")

# ===============================================================
# MAIN LOOP
# ===============================================================
while True:
    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()

    if not ret1 or not ret2:
        break

    frame1 = cv2.resize(frame1, (FRAME_WIDTH, FRAME_HEIGHT))
    frame2 = cv2.resize(frame2, (FRAME_WIDTH, FRAME_HEIGHT))

    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # -----------------------------------------------------------
    # SSIM Difference
    # -----------------------------------------------------------
    ssim_score, diff = ssim(gray1, gray2, full=True)
    diff = (diff * 255).astype("uint8")

    thresh = cv2.threshold(diff, 200, 255, cv2.THRESH_BINARY_INV)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    diff_boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 70:
            x, y, w, h = cv2.boundingRect(cnt)
            diff_boxes.append((x, y, w, h))
            cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.rectangle(frame2, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # -----------------------------------------------------------
    # Optical Flow
    # -----------------------------------------------------------
    flow = cv2.calcOpticalFlowFarneback(
        gray1, gray2, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )

    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    motion_difference = float(np.mean(mag))

    # -----------------------------------------------------------
    # SAVE ANALYSIS
    # -----------------------------------------------------------
    analysis.append({
        "frame": frame_index,
        "ssim_score": float(ssim_score),
        "motion_difference": motion_difference,
        "difference_boxes": diff_boxes,
    })

    combined = np.hstack((frame1, frame2))
    output_video.write(combined)

    cv2.imshow("Video Comparison (Press Q to Quit)", combined)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame_index += 1

# ===============================================================
# SAVE JSON REPORT
# ===============================================================
with open(REPORT_FILE, "w") as f:
    json.dump(analysis, f, indent=4)

cap1.release()
cap2.release()
output_video.release()
cv2.destroyAllWindows()

print("\n==============================")
print("     ANALYSIS COMPLETE")
print("==============================")
print(f"✔ Output Video Saved: {OUTPUT_VIDEO}")
print(f"✔ JSON Report Saved:  {REPORT_FILE}")

# ===============================================================
# GENERATE PDF REPORT
# ===============================================================
create_pdf_report(REPORT_FILE, PDF_FILE)
print(f"✔ PDF Report Saved:   {PDF_FILE}\n")
