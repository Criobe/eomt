use data_engineering to convert fiftyone data into coco

fiftyone datasets export banggai_extended_annotated -d data/coral_annotation_eomt/banggai_extended_annotated/val -f gt_polylines -t fiftyone.types.COCODetectionDataset --filters tags=val


fiftyone datasets export banggai_extended_annotated -d data/coral_annotation_eomt/banggai_extended_annotated/train -f gt_polylines -t fiftyone.types.COCODetectionDataset --filters tags=train


