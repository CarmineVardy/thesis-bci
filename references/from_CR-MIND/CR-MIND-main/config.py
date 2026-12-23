# EEGHEAL_DIR = 'E:/Datasets/eegheal/'
# EEGHEAL_DIR = 'E:/Datasets/HPEM/'
# JEONG2020_DIR = 'D:/Documents/Datasets/Jeong2020/RawData/RawData/'
# JEONG2020_DIR = 'E:/Datasets/Jeong2020/RawData/RawData/'
# error file: sub2 session2 / sub6 session2 / sub13 session3 / sub23 session1 / sub 17 session3 / sub 22 session3


EEGHEAL_DIR = 'D:/Datasets/eegheal/'
JEONG2020_DIR = 'D:/Documents/Datasets/Jeong2020/RawData/'

SUBJECTS = {

    'eegheal': {
        'arm_reaching': ["1", "2", "3", "4", "5", "6", "7", "8","10"],

        'lifting': ["1", "2", "3", "4", "5", "6", "7", "8","10"],

    },
    'Jeong2020': [i for i in range(1, 26) if i not in [6, 13,17, 22,23]]
}
