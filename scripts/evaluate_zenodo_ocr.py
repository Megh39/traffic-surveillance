#!/usr/bin/env python
"""Evaluate OCR against the Zenodo number_plate.xlsx ground truth.

Default assumes full vehicle images: YOLO plate detection followed by PaddleOCR.
Use --images-are-crops if each image is already a tight plate crop.
"""
from __future__ import annotations
import argparse, csv, json, uuid
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def normalize(s):
    # Case-insensitive and whitespace-insensitive; punctuation is preserved.
    return ''.join(str(s).upper().split())


def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]
        for j,cb in enumerate(b,1):
            cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(ca!=cb)))
        prev=cur
    return prev[-1]


def extract_paddleocr_v3_text(result):
    """Extract recognized strings from PaddleOCR 3.x predict() results.

    PaddleOCR 3.x returns structured OCRResult objects with a `rec_texts`
    field. It does not return the old OCR 2.x line tuples.
    """
    if result is None:
        return ''

    pages = result if isinstance(result, (list, tuple)) else [result]
    pieces = []
    found_rec_texts = False

    for page in pages:
        if page is None:
            continue

        # OCRResult in PaddleOCR 3.x is dict-like.
        if hasattr(page, 'get'):
            texts = page.get('rec_texts', None)

            # Support a nested result dictionary if a wrapper returns one.
            if texts is None:
                nested = page.get('res', None)
                if nested is not None and hasattr(nested, 'get'):
                    texts = nested.get('rec_texts', None)
        else:
            texts = None

        if texts is None:
            continue

        found_rec_texts = True
        if isinstance(texts, str):
            texts = [texts]

        for recognized_text in texts:
            if recognized_text is not None:
                pieces.append(str(recognized_text))

    if pages and not found_rec_texts:
        first = next((page for page in pages if page is not None), None)
        keys = list(first.keys()) if hasattr(first, 'keys') else []
        raise TypeError(
            'Unexpected PaddleOCR 3.x result structure: could not find '
            f'`rec_texts`. Result type: {type(first).__name__}; keys: {keys}. '
            'Stop evaluation and inspect the PaddleOCR result format.'
        )

    return ''.join(pieces).strip()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',type=Path,default=ROOT/'data/number_plate/images')
    p.add_argument('--labels',type=Path,default=ROOT/'data/number_plate/number_plate.xlsx')
    p.add_argument('--weights',type=Path,default=None,help='Optional local plate-detector checkpoint. If omitted, downloads the same pretrained Hugging Face detector used by anpr.py.')
    p.add_argument('--images-are-crops',action='store_true')
    p.add_argument('--confidence',type=float,default=0.25)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--device',default='cpu')
    p.add_argument('--limit',type=int,default=None)
    p.add_argument('--output-root',type=Path,default=ROOT/'benchmark_evaluation/zenodo')
    args=p.parse_args()
    if not args.images.is_dir(): raise FileNotFoundError(f'Image directory not found: {args.images}')
    if not args.labels.is_file(): raise FileNotFoundError(f'Excel ground truth not found: {args.labels}')
    df=pd.read_excel(args.labels)
    required={'Image','GroundTruthNumber'}
    if not required.issubset(df.columns): raise ValueError(f'Excel must contain columns {sorted(required)}; found {list(df.columns)}')
    df=df.dropna(subset=['Image','GroundTruthNumber'])
    label_map={str(row['Image']).strip():str(row['GroundTruthNumber']).strip() for _,row in df.iterrows()}
    paths=sorted(x for x in args.images.iterdir() if x.is_file() and x.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'})
    available_names={x.name for x in paths}

    def canonical_stem(filename):
        # Ignore spaces, parentheses, punctuation, and letter case in the
        # filename stem. Extension is handled separately by exact matching
        # first, then intentionally ignored as a fallback.
        stem=Path(filename).stem
        return ''.join(ch.casefold() for ch in stem if ch.isalnum())

    canonical_index={}
    for image_path in paths:
        key=canonical_stem(image_path.name)
        canonical_index.setdefault(key, []).append(image_path.name)

    def resolve_image_name(label_name):
        # First preserve exact filename matches.
        if label_name in available_names:
            return label_name

        # Fallback matches names such as C270.png -> C (270).png,
        # DL36.png -> DL (36).png, or Y1.png -> Y (1).png.
        # This also tolerates a different image extension if the stem
        # uniquely identifies the file.
        key=canonical_stem(label_name)
        candidates=canonical_index.get(key, [])
        if len(candidates)==1:
            return candidates[0]
        if len(candidates)>1:
            raise ValueError(
                f'Ambiguous image filename {label_name!r}; matches: {candidates[:10]}'
            )
        return None

    resolved_label_map={}
    missing=[]
    for label_name, ground_truth in label_map.items():
        actual_name=resolve_image_name(label_name)
        if actual_name is None:
            missing.append(label_name)
            continue
        if actual_name in resolved_label_map and resolved_label_map[actual_name] != ground_truth:
            raise ValueError(f'Multiple spreadsheet entries resolve to {actual_name!r} with different ground-truth labels.')
        resolved_label_map[actual_name]=ground_truth
    if missing:
        raise FileNotFoundError(f'{len(missing)} spreadsheet image filenames are missing; first examples: {missing[:10]}')
    label_map=resolved_label_map
    if args.limit is not None:
        # Limit labeled images, not the first arbitrary filenames in the folder.
        labeled_paths=[x for x in paths if x.name in label_map]
        paths=labeled_paths[:args.limit]
    
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(lang="en", use_textline_orientation=True)
    detector=None
    detector_weights=None
    if not args.images_are_crops:
        from ultralytics import YOLO
        if args.weights is not None:
            if not args.weights.is_file():
                raise FileNotFoundError(f'Local detector weights not found: {args.weights}')
            detector_weights=args.weights.resolve()
        else:
            from huggingface_hub import hf_hub_download
            detector_weights=Path(hf_hub_download(
                repo_id='Koushim/yolov8-license-plate-detection',
                filename='best.pt'
            ))
        detector=YOLO(str(detector_weights))
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    out=args.output_root/f'run_{run_id}'; out.mkdir(parents=True,exist_ok=False)
    rows=[]; exact=0; total_chars=0; total_edits=0; evaluated=0; skipped=[]
    for idx,path in enumerate(paths,1):
        if path.name not in label_map:
            skipped.append(path.name); continue
        gt=label_map[path.name]
        crops=[]
        if args.images_are_crops:
            crops=[path]
        else:
            pred=detector.predict(source=str(path),conf=args.confidence,imgsz=args.imgsz,device=args.device,verbose=False)[0]
            if pred.boxes is not None and len(pred.boxes)>0:
                # Select the highest-confidence plate box; avoid reading multiple boxes as a single plate string.
                best=int(pred.boxes.conf.argmax().item())
                x1,y1,x2,y2=map(int,pred.boxes.xyxy[best].cpu().tolist())
                import cv2
                image=cv2.imread(str(path))
                if image is not None:
                    h,w=image.shape[:2]; x1=max(0,x1); y1=max(0,y1); x2=min(w,x2); y2=min(h,y2)
                    if x2>x1 and y2>y1:
                        crop_path=out/'temporary_crop.jpg'; cv2.imwrite(str(crop_path),image[y1:y2,x1:x2]); crops=[crop_path]
        pred_text=''
        if crops:
            result = ocr.predict(str(crops[0]))
            pred_text = extract_paddleocr_v3_text(result)
        if not args.images_are_crops:
            crop_path=out/'temporary_crop.jpg'
            if crop_path.exists(): crop_path.unlink()
        gt_norm=normalize(gt); pred_norm=normalize(pred_text)
        edits=edit_distance(pred_norm,gt_norm)
        total_edits+=edits; total_chars+=len(gt_norm); evaluated+=1
        if pred_norm==gt_norm: exact+=1
        rows.append({'image':path.name,'ground_truth':gt,'prediction':pred_text,'normalized_ground_truth':gt_norm,'normalized_prediction':pred_norm,'exact_match':pred_norm==gt_norm,'edit_distance':edits,'ground_truth_characters':len(gt_norm)})
        if idx%100==0 or idx==len(paths): print(f'Checked {idx}/{len(paths)} files; labeled/evaluated {evaluated}')
    with (out/'per_image_ocr_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['image']); writer.writeheader(); writer.writerows(rows)
    summary={'dataset':'Zenodo Number Plate Number Identification Dataset','images_directory':str(args.images.resolve()),'labels_file':str(args.labels.resolve()),'images_are_crops':args.images_are_crops,'detector_weights':None if args.images_are_crops else str(detector_weights),'confidence_threshold':None if args.images_are_crops else args.confidence,'device':args.device,'images_in_directory':len(paths),'ground_truth_rows':len(label_map),'evaluated_images':evaluated,'unlabeled_images_skipped':len(skipped),'missing_label_images':len(missing),'normalization':'uppercase and remove whitespace; preserve punctuation','filename_mapping':'exact match first; spreadsheet Cn.png/Yn.png may resolve to actual C (n).png/Y (n).png or C(n).png/Y(n).png filenames','exact_match_accuracy':exact/evaluated if evaluated else None,'exact_matches':exact,'character_error_rate':total_edits/total_chars if total_chars else None,'total_character_edits':total_edits,'total_ground_truth_characters':total_chars,'cer_definition':'sum Levenshtein edits / total normalized ground-truth characters','protocol':'Project OCR evaluation protocol; not claimed to be a metric protocol prescribed by the dataset owner.'}
    (out/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (out/'skipped_unlabeled_images.txt').write_text('\n'.join(skipped),encoding='utf-8')
    print(f'Results saved to: {out}'); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
