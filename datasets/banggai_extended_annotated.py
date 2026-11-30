from datasets.coral_instance import CoralDataset, CoralInstance, CoralStuffDataset

NUM_CLASSES = 10
CLASS_MAPPING = {i: i - 1 for i in range(1, NUM_CLASSES + 1)}
# 1:Acropora, 2:Astreopora, 3:Fungia, 4:Group1, 5:Millepora,
# 6:Montipora, 7:Other, 8:Pavona/Leptoseris, 9:Pocillopora, 10:Porites


class BanggaiExtendedAnnotatedDataset(CoralDataset):
    CLASS_MAPPING = CLASS_MAPPING


class BanggaiExtendedAnnotatedStuffDataset(CoralStuffDataset):
    CLASS_MAPPING = CLASS_MAPPING


class BanggaiExtendedAnnotated(CoralInstance):
    DATASET_CLASS = BanggaiExtendedAnnotatedDataset
    NUM_CLASSES = NUM_CLASSES
