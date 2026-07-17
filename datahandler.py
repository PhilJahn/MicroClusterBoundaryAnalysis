import os

#from capymoa.datasets import Electricity, RBFm_100k, Hyper100k # commented out as no Java on server
import numpy as np
import sklearn
from numpy.random import PCG64
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from ucimlrepo import fetch_ucirepo

from utils import get_noise_labels


def read_file(dsname):
    dic = {}
    classmember = 0
    try:
        data = np.load(f"./data/{dsname}.npy")
        x = data[:, :-1]
        label = data[:, -1]
        return x, label
    except FileNotFoundError:
        if dsname == "kddcup99":
            data, label = sklearn.datasets.fetch_kddcup99(return_X_y =True, download_if_missing=True, data_home="./data/sklearn_download/")
            symbolic_columns = [1,2,3,6,11,20,21]
            continuous_columns = list(range(len(data[0])))
            for i in symbolic_columns:
                continuous_columns.remove(i)
            data = data[:, continuous_columns]
            _, label = np.unique(label, return_inverse=True)
            return data, label
        elif dsname == "covertype":
            data, label = sklearn.datasets.fetch_covtype(return_X_y =True, download_if_missing=True, data_home="./data/sklearn_download/")
            _, label = np.unique(label,return_inverse=True)
            return data, label
        elif dsname == "pokerhand": # UCI: 10.24432/C5KW38, Robert Cattral, Franz Oppacher, licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license.
            if not os.path.exists("./data/uci_download/pokerhand_label.npy"):
                pokerhand = fetch_ucirepo(id=158)
                X = pokerhand.data.features.to_numpy()
                y = pokerhand.data.targets.to_numpy()
                np.save("./data/uci_download/pokerhand_data.npy", X)
                np.save("./data/uci_download/pokerhand_label.npy", y)
            X = np.load("./data/uci_download/pokerhand_data.npy", allow_pickle=True)
            y = np.load("./data/uci_download/pokerhand_label.npy", allow_pickle=True)
            y = y.reshape(1, len(y))[0]
            return X, y
        elif dsname == "pendigits": # UCI: DOI:10.24432/C5MG6K, E. Alpaydin, Fevzi. Alimoglu, licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license.
            if not os.path.exists("./data/uci_download/pendigits_label.npy"):
                pendigits = fetch_ucirepo(id=81)
                X = pendigits.data.features.to_numpy()
                y = pendigits.data.targets.to_numpy()
                np.save("./data/uci_download/pendigits_data.npy", X)
                np.save("./data/uci_download/pendigits_label.npy", y)
            X = np.load("./data/uci_download/pendigits_data.npy", allow_pickle=True)
            y = np.load("./data/uci_download/pendigits_label.npy", allow_pickle=True)
            y = y.reshape(1, len(y))[0]
            return X, y
        elif dsname == "adult":
            # UCI: DOI:10.24432/C5XW20, Barry Becker, Ronny Kohavi, licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license.
            # Preprocessed: Pustozerova, A., & Schuster, V. (2024). Adult dataset preprocessed [Data set]. Zenodo. https://doi.org/10.5281/zenodo.12533514, licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license.
            if not os.path.exists("./data/adult/adult_full.txt"):
                file1 = open("./data/adult/adult_train.csv", "r")
                file1_lines = file1.readlines()
                #print(len(file1_lines))
                file2 = open("./data/adult/adult_test.csv", "r")
                file2_lines = file2.readlines()
                #print(len(file2_lines))
                file3 = open("./data/adult/adult_full.txt", "w")
                for line in file1_lines:
                    file3.write(line)
                for line in file2_lines:
                    file3.write(line)
                file3.close()
            file = open("./data/adult/adult_full.txt", "r")
        elif dsname == "starlightcurves":
            file = open("./data/usp_download/StarLightCurves.csv", "r")
        elif dsname == "mirs":
            file = open("./data/usp_download/MIRS.csv", "r")
        elif dsname == "electricity":
            file = open("./data/usp_download/Electricity.csv", "r")
        elif dsname == "sensorstream":
            file = open("./data/usp_download/SensorStream.csv", "r")
        elif dsname == "iabrupt":
            file = open("./data/usp_download/INSECTS abrupt_balanced.csv", "r")
        elif dsname == "iincremental":
            file = open("./data/usp_download/INSECTS incremental_balanced.csv", "r")
        elif dsname == "ireocurring":
            file = open("./data/usp_download/INSECTS incremental-reoccurring_balanced.csv", "r")
        elif dsname == "igradual":
            file = open("./data/usp_download/INSECTS gradual_balanced.csv", "r")
        elif dsname == "iabruptreocurring":
            file = open("./data/usp_download/INSECTS incremental-abrupt_balanced.csv", "r")
        else:
            raise FileNotFoundError
    x = []
    label = []
    for line in file:
        if (line.startswith("@") or line.startswith("%") or ("class" in line and dsname not in ["hyper", "rbfm"]) or "duration" in line or len(
                line.strip()) == 0 or "fnlwgt" in line):
            pass
        else:
            j = line.split(",")
            if ("?" in j):
                continue
            k = []


            if dsname == "adult":
                temp = j.pop(6) # prediction target is at position 6, move to end
                j.append(temp)
            for i in range(len(j) - 1):
                k.append(float(j[i]))
            if (not j[len(j) - 1].startswith("noise") and not j[len(j) - 1].startswith("-1")):
                clsname = j[len(j) - 1].rstrip()
                if (clsname in dic.keys()):
                    label.append(dic[clsname])
                else:
                    dic[clsname] = classmember
                    label.append(dic[clsname])
                    classmember += 1
            else:
                label.append(-1)
            x.append(k)
    #print(x[0])
    file.close()
    return np.array(x), np.array(label).reshape(1, len(label))[0]

def load_data(dsname, seed=0, batch=None, batch_max=None, scale=True, standard=False):
    generator = np.random.Generator(PCG64(seed))
    X, y = read_file(dsname)
    if scale:
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X)
    if standard:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    #y = get_noise_labels(y)

    if batch is not None and batch_max is not None:
        X = X[:batch*batch_max]
        y = y[:batch*batch_max]
    X = X.astype(np.double)
    return X, y

if __name__ == "__main__":
    for dataset in ["mirs", "starlightcurves",  "pendigits", "electricity", "adult", "iabrupt", "kddcup99", "covertype",  "pokerhand", "sensorstream",
                    ]:
        data, label = load_data(dataset)
        print(dataset, data.shape, label.shape, len(np.unique(label)))