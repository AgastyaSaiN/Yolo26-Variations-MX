Optional. Labelled test pictures to measure accuracy (mAP, precision, recall, F1). Detect: 5 numbers per label line. OBB (rotated): x1 y1 x2 y2 x3 y3 x4 y4 per line (0-1 or pixels), optionally with the class number first; the .txt may sit next to the picture.
To give one model its own test set, use a sub-folder named like the model: put_test_pictures_here/yolo26n-obb/images/... and labels/...
Layout A (YOLO):   images/<any folder>/*.jpg   and   labels/<same folder>/*.txt   (one .txt per picture, YOLO format: class x_center y_center width height, 0-1)
Layout B:          a data.yaml file that points to the pictures
Class numbers must be the ones of the model (COCO: 0-79).
For a quick COCO test set (downloads 500 pictures, about 80 MB):
   python lib/make_coco_testset.py --ann instances_val2017.json --out put_test_pictures_here --n 500
