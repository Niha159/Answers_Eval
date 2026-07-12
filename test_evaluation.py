import os
import sys
from pathlib import Path

# Add app to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
load_dotenv()

from app.services.wizard_store import WIZARD_DIR
from app.services.evaluator import evaluate_answers_from_paths

print("=================== EVALUATION SYSTEM TEST ===================")
api_key = os.getenv("GEMINI_API_KEY", "").strip()
print(f"OCR Provider configured: {os.getenv('OCR_PROVIDER')}")
print(f"Gemini API Key configured: {'YES (Hidden)' if api_key and 'your_gemini_api_key' not in api_key else 'NO'}")

# Find files in WIZARD_DIR
if not WIZARD_DIR.exists():
    print("WIZARD_DIR does not exist. Please run the web app and upload files first.")
    sys.exit(1)

model_files = list(WIZARD_DIR.glob("*__model__*"))
student_files = list(WIZARD_DIR.glob("*__student_*"))

if not model_files or not student_files:
    print("Could not find uploaded files in WIZARD_DIR. Please make sure you uploaded them in the app.")
    print(f"Files found in WIZARD_DIR: {[f.name for f in WIZARD_DIR.glob('*')]}")
    sys.exit(1)

# Group by wizard run ID
runs = {}
for f in model_files:
    run_id = f.name.split("__")[0]
    runs[run_id] = {"model": str(f), "students": []}

for f in student_files:
    run_id = f.name.split("__")[0]
    if run_id in runs:
        runs[run_id]["students"].append(str(f))

# Let's take the first run with students
target_run_id = None
for rid, data in runs.items():
    if data["students"]:
        target_run_id = rid
        break

if not target_run_id:
    print("No complete wizard run found with both model and student files.")
    sys.exit(1)

run_data = runs[target_run_id]
print(f"\nEvaluating Run: {target_run_id}")
print(f"Model Answer Key: {Path(run_data['model']).name}")
print(f"Student Answers: {[Path(s).name for s in run_data['students']]}")

if not api_key or "your_gemini_api_key" in api_key:
    print("\n[WARNING] GEMINI_API_KEY is not configured in .env yet.")
    print("Please set your Gemini API key in the '.env' file in the project root to run handwriting OCR.")
    print("Skipping evaluation run to avoid Tesseract gibberish.")
    sys.exit(0)

try:
    results = evaluate_answers_from_paths(
        model_path=run_data["model"],
        student_paths=run_data["students"],
        full_marks=15.0, # 3 questions, 5 marks each = 15 total
        wizard_id=target_run_id
    )
    
    print("\n=================== EVALUATION RESULTS ===================")
    for res in results:
        print(f"\nStudent: {res['student_name']} (USN: {res['usn']})")
        print(f"OCR Quality Score: {res['ocr_quality']} (Needs Manual Review: {res['needs_manual_review']})")
        print(f"Total Marks Awarded: {res['total_marks_awarded']} / {res['total_max_marks']}")
        print(f"Overall Performance: {res['overall_performance']} (Grade: {res['grade']})")
        
        print("\nQuestion-by-Question breakdown:")
        for q in res["questions"]:
            print(f"  - {q['q_num']}: {q['question_text']}")
            print(f"    Student Answer: {repr(q['student_answer'])}")
            print(f"    Marks Awarded: {q['marks_awarded']} / {q['max_marks']}")
            print(f"    Remarks: {q['remarks']}")
            print(f"    Similarity Score: {q['similarity']:.4f}")
            
except Exception as e:
    print(f"\nError during evaluation: {e}")
    import traceback
    traceback.print_exc()
