from datasets.coral_instance import CoralDataset, CoralInstance, CoralStuffDataset

NUM_CLASSES = 16
CLASS_MAPPING = {i: i - 1 for i in range(1, NUM_CLASSES + 1)}
# 1:Acanthastrea, 2:Acropora, 3:Astreopora, 4:Atrea, 5:Fungia,
# 6:Goniastrea, 7:Leptastrea, 8:Merulinidae, 9:Millepora, 10:Montastrea,
# 11:Montipora, 12:Other, 13:Pavona/Leptoseris, 14:Pocillopora, 15:Porites, 16:Psammocora


class CriobeFineGrainedAnnotatedDataset(CoralDataset):
    CLASS_MAPPING = CLASS_MAPPING


class CriobeFineGrainedAnnotatedStuffDataset(CoralStuffDataset):
    CLASS_MAPPING = CLASS_MAPPING


class CriobeFineGrainedAnnotated(CoralInstance):
    DATASET_CLASS = CriobeFineGrainedAnnotatedDataset
    NUM_CLASSES = NUM_CLASSES
