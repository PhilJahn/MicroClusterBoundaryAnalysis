import copy
import math
from timeit import default_timer

import numpy as np
from sklearn.naive_bayes import GaussianNB

import utils
from boundary_handler import get_boundary
from datahandler import load_data
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import scipy.stats as stats


class INBClustream:
    # max_mc: q
    # init_num: InitNumber
    # mbf: t
    # delta: delta
    # m: m
    def __init__(self, max_mc: int, init_num: int = None, mbf: float = 2.0, one_mbf: float = 1.0, m: int = 10,
                 delta: float = 512, minc = 10, threshold = 0.8,
                 random_state: int = 0, b=1, l=0, eps=0.16, dist="euclidean", boundary_type="normed_deviation",
                 one_boundary_type="closest_mc",
                 window=None, verbose=False):
        super().__init__()
        self.max_mc = max_mc
        if init_num is not None:
            self.init_num = init_num
        else:
            self.init_num = max_mc
        self.mbf = mbf
        self.one_mbf = one_mbf
        self.delta = delta
        self.m = m
        self.minc = minc
        self.threshold = threshold

        self.init_storage = []
        self.init_timestamps = []
        self.initialized = False
        self.random_state = random_state
        self.mc_id = 0
        self.mcs = {}

        self.mc_pos = {}

        self.b = b
        self.l = l
        self.dist = dist
        self.boundary_type = boundary_type
        self.one_boundary_type = one_boundary_type

        self.verbose = verbose

        self.t = 0
        self.window = window
        self.d_ctr = 0
        self.eps = eps

        self.data_window = []

    def learn_one(self, x, t: int = None):
        if self.window is not None:
            self.t = self.d_ctr // self.window
        elif t is not None:
            self.t = t
        self.d_ctr += 1
        x = np.array(x)
        event_log = ""
        self.data_window.append(x)
        if len(self.data_window) > self.init_num:
            self.data_window = self.data_window[1:]
            assert len(self.data_window) == self.init_num
        if not self.initialized:
            self.init_storage.append(x)
            self.init_timestamps.append(self.t)
            if len(self.init_storage) == self.init_num:
                if self.init_num <= self.max_mc:  # no need for k-Means if we can just use the instances as initial MCs
                    clustering = list(range(len(self.init_storage)))
                else:
                    kmeans = KMeans(n_clusters=self.max_mc, random_state=self.random_state)
                    clustering = kmeans.fit_predict(self.init_storage)
                for i in range(len(self.init_storage)):
                    if clustering[i] not in self.mcs.keys():
                        self.init_mc(self.init_storage[i], self.init_timestamps[i], mc_id=clustering[i])
                    else:
                        mc = self.mcs[clustering[i]]
                        mc.insert_one(self.init_storage[i], self.init_timestamps[i])
                for mc_id, mc in self.mcs.items():
                    assert mc.mc_id == mc_id
                    self.update_mc(mc)
                self.initialized = True
                return clustering[-1], "initialized;"
            else:
                return -1, "initialization;"
        else:
            best_inb_mc_id = None
            best_inb_mc_prob = 0
            for mc_id, mc in self.mcs.items():
                if mc.inb is not None:
                    pred = mc.inb.predict(x.reshape(1, -1))[0]
                    #print(pred)
                    if pred > best_inb_mc_prob:
                        best_inb_mc_id = mc_id
                        best_inb_mc_prob = pred
            if best_inb_mc_prob >= self.threshold:
                self.mcs[best_inb_mc_id].insert_one(x, self.t)
                self.update_mc(self.mcs[best_inb_mc_id])
                event_log = f"inb insert {best_inb_mc_id} ({best_inb_mc_prob:.3f});"
                return best_inb_mc_id, event_log
            else:
                closest_mc_id, nn_dist = self.find_closest_mc_id(x, return_distance=True)
                boundary = self.mcs[closest_mc_id].get_mc_boundary()
                if nn_dist <= boundary:  # within the maximum boundary vs outside of maximum boundary, edge case 0 distance with 0 radius (due to duplicates) produces constant influx of micro-clusters, so interpreted as less and equals for insertion
                    self.mcs[closest_mc_id].insert_one(x, self.t)
                    self.update_mc(self.mcs[closest_mc_id])
                    if self.verbose:
                        print("insert", closest_mc_id)
                    event_log = f"insert {closest_mc_id} ({nn_dist:.3f} <= {boundary:.3f});"
                    return closest_mc_id, event_log
                else:
                    # prune relevance timestamp
                    del_mc_ids = []
                    for mc_id, mc in self.mcs.items():
                        if mc.relevance_stamp < self.t - self.delta:
                            del_mc_ids.append(mc_id)
                    for mc_id in del_mc_ids:
                        if self.verbose:
                            print("delete", mc_id, self.mcs[mc_id].mc_history)
                        event_log += "delete " + str(mc_id) + ";"
                        self.delete_mc(mc_id)

                    # merge closest
                    if len(self.mcs) >= self.max_mc:
                        nmc1 = None
                        nmc2 = None
                        min_dist = np.inf
                        for mc_id, mc in self.mcs.items():
                            mc2_id, dist = self.find_closest_mc_id(mc.mean, [mc_id], return_distance=True)
                            if dist < min_dist:
                                if self.mcs[mc_id].n > self.mcs[mc2_id].n:
                                    nmc1 = self.mcs[mc_id]
                                    nmc2 = self.mcs[mc2_id]
                                else:
                                    nmc2 = self.mcs[mc_id]
                                    nmc1 = self.mcs[mc2_id]
                                min_dist = dist
                        # merge into bigger one (always nmc_1)
                        nmc1.merge(nmc2)
                        self.update_mc(nmc1)
                        self.delete_mc(nmc2.mc_id)
                        if self.verbose:
                            print("merge", nmc1.mc_id, nmc2.mc_id, flush=True)
                        event_log += f"merge {nmc2.mc_id} into {nmc1.mc_id} ({min_dist:.3f});"
                        del nmc2
                    assert len(self.mcs) < self.max_mc
                    new_mc_id = self.init_mc(x, self.t)
                    new_mc = self.mcs[new_mc_id]
                    self.update_mc(new_mc)
                    event_log += "new " + str(new_mc_id) + ";"
                    return new_mc_id, event_log

    def update_mc(self, updated_mc):
        updated_mc_id = updated_mc.mc_id
        self.mc_pos[updated_mc_id] = updated_mc.mean

    def delete_mc(self, del_id):
        self.mcs.pop(del_id)
        if del_id in self.mc_pos.keys():
            self.mc_pos.pop(del_id)

    def find_closest_mc_id(self, pos, exclusion=None, return_distance=False):
        min_dist = np.inf
        closest_mc_id = None
        if exclusion is None:
            exclusion = []

        id_list = []
        pos_list = []
        for mc_id, mc_pos in self.mc_pos.items():
            if mc_id not in exclusion:
                pos_list.append(mc_pos)
                id_list.append(mc_id)
        dists = utils.distance_calc(pos, pos_list, dist=self.dist)
        closest_index = np.argmin(dists)
        min_dist = dists[closest_index]
        closest_mc_id = id_list[closest_index]
        #         #assert np.allclose(self.mc_pos[mc_id], mc.mean)
        #         dist = mc.get_distance(pos)
        #         if dist < min_dist:
        #             closest_mc_id = mc_id
        #             min_dist = dist
        if return_distance:
            return closest_mc_id, min_dist
        else:
            return closest_mc_id

    def learn(self, xs: list, timestamps: list = None):
        mc_ids = []
        event_logs = []
        for i in range(len(xs)):
            mc_id, event_log = self.learn_one(xs[i], timestamps[i])
            mc_ids.append(mc_id)
            event_logs.append(event_log)
        return mc_ids, event_logs

    def init_mc(self, instance, timestamp, mc_id=None):
        if mc_id is None:
            mc_id = self.mc_id
        assert mc_id not in self.mcs.keys()
        cf2x = []
        cf1x = []
        cf2t = timestamp ** 2
        cf1t = timestamp
        for d in range(len(instance)):
            cf2x.append(instance[d] ** 2)
            cf1x.append(instance[d])
        # undecayed since just initialized, even if decay
        mc = INBCluStreamMicroCluster(handler=self, mc_id=mc_id, cf2x=cf2x, cf1x=cf1x, cf2t=cf2t, cf1t=cf1t, n=1,
                                   t=timestamp, count=1, minc=self.minc,
                                   m=self.m, mbf=self.mbf, one_mbf=self.one_mbf, b=self.b, l=self.l, eps=self.eps,
                                   dist=self.dist,
                                   boundary_type=self.boundary_type, one_boundary_type=self.one_boundary_type,
                                   data=instance)
        self.mcs[mc_id] = mc
        self.mc_id = max(self.mcs.keys()) + 1
        return mc_id

    def get_summary(self):
        return copy.deepcopy(self.mcs)


class INBCluStreamMicroCluster:
    def __init__(self, handler, mc_id, cf2x, cf1x, cf2t, cf1t, n, t, count, minc, m, mbf, one_mbf, b, l, eps, dist,
                 boundary_type, one_boundary_type, data):

        """
        :param mc_id: micro-clustering id -> unique
        :param cf2x: CF2X: Sum of Squares for instances
        :param cf1x: CF2X: Linear Sum for instances
        :param cf2t: CF2T: Sum of Squares for timesteps
        :param cf1t: CF1T: Linear Sum for timesteps
        :param n: number of instances
        :param t: current timestamp
        :param count: historical numer of instances
        :param mbf: maximum boundary factor (hyperparameter of main method)
        :param b: b for exponential decay (hyperparameter of main method)
        :param l: lambda for exponential decay (hyperparameter of main method)
        :param dist: distance function (hyperparameter of main method)
        """

        #content
        self.mc_id = mc_id
        self.cf2x = copy.deepcopy(cf2x)
        self.cf1x = copy.deepcopy(cf1x)
        self.cf2t = cf2t
        self.cf1t = cf1t
        self.n = n
        self.dist_sum = 0
        self.max_dist = 0
        self.last_update = t
        self.minc = minc

        #helpers
        self.count = count
        self.mc_history = [mc_id]
        self.mc_data = [data]
        self.handler = handler

        #hyperparameters
        self.m = m
        self.b = b
        self.l = l
        self.eps = eps
        self.mbf = mbf
        self.one_mbf = one_mbf
        self.dist = dist
        self.boundary_type = boundary_type
        self.one_boundary_type = one_boundary_type

        #calculated metrics
        self.mean = None
        self.stdev = None
        self.metric_update = None
        self.relevance_stamp = None
        self.recalc_metrics(self.last_update)  # calculate mean + stdev

        self.use_parent_for_others = True
        self.mc_pos = None
        self.inb = None
        if self.n >= self.minc:
            self.train_inb_classifier(None)

    def get_mc_boundary(self):
        if self.count == 0:
            return 0
        elif self.count >= 1:
            if self.use_parent_for_others:
                mc_pos = copy.deepcopy(self.handler.mc_pos)
            else:
                mc_pos = self.mc_pos
            cf2 = np.array(self.cf2x)
            cf1 = np.array(self.cf1x)
            n = self.n
            dist_sum = self.dist_sum
            max_dist = self.max_dist
            data = np.array(self.mc_data)
            if self.count == 1:
                boundary = self.one_mbf * get_boundary(self.one_boundary_type, direction="inclusive", mc_id=self.mc_id,
                                                       cf2=cf2, cf1=cf1, n=n, data=data, mc_pos=mc_pos, eps=self.eps,
                                                       dist_sum=dist_sum, max_dist=max_dist, bypass=False,
                                                       distance=self.dist)
            else:
                #print(self.mc_id)
                boundary = self.mbf * get_boundary(self.boundary_type, direction="inclusive", mc_id=self.mc_id, cf2=cf2,
                                                   cf1=cf1, n=n, data=data, mc_pos=mc_pos, eps=self.eps,
                                                   dist_sum=dist_sum, max_dist=max_dist, bypass=False,
                                                   distance=self.dist)
            # https://stackoverflow.com/questions/944700/how-to-check-for-nan-values
            if boundary < 0 or math.isnan(boundary):
                return 0
            else:
                return boundary
        else:
            raise ValueError("Negative Count")

    def train_inb_classifier(self, mean2, mc_data2):
        ds = copy.deepcopy(self.handler.data_window)
        mc_pos = [mc.mean for mc in self.handler.mcs.values()]
        ds.extend(mc_pos)
        mc_data_str1 = [str(dp) for dp in self.mc_data]
        mc_data_str1.append(str(self.mean))
        if mc_data2 is not None:
            mc_data_str2 = [str(dp) for dp in mc_data2]
        else:
            mc_data_str2 = []
        mc_data_str2.append(str(mean2))

        labels = np.zeros(len(ds))
        for i in range(len(ds)):
            dp = ds[i]
            str_ds = str(dp)
            if str_ds in mc_data_str1 or str_ds in mc_data_str2:
                labels[i] = 1

        assert 1 in labels
        self.inb = GaussianNB().fit(ds, labels)
        #print("learned classifier")


    def insert(self, n2, count2, cf2x2, cf1x2, cf2t2, cf1t2, dist_sum2, max_dist2, timestamp, mc_history2, mc_data2, inb2):
        max_ts = max(timestamp, self.last_update)
        dcf_1 = self.b ** (-self.l * (max_ts - self.last_update))
        dcf_2 = self.b ** (-self.l * (max_ts - timestamp))

        for d in range(len(cf2x2)):
            self.cf2x[d] = dcf_1 * self.cf2x[d] + dcf_2 * cf2x2[d]
            self.cf1x[d] = dcf_1 * self.cf1x[d] + dcf_2 * cf1x2[d]
        self.n = dcf_1 * self.n + dcf_2 * n2
        self.dist_sum = dcf_1 * self.dist_sum + dcf_2 * dist_sum2
        #print(self.mc_id, "inserted", self.dist_sum)
        self.max_dist = max(max_dist2, self.max_dist)
        #print(self.n, self.inb)
        if self.n >= self.minc and self.inb is None: # need to train new classifier
            assert inb2 == None # we merge smaller into larger -> should not have classifier yet if self doesn't have one
            self.train_inb_classifier(np.array(cf1x2)/n2, mc_data2)
        elif self.inb is not None and len(mc_data2) > 0:
            self.inb.partial_fit(mc_data2, np.ones(len(mc_data2)))

        # no aging on timestamps
        self.cf2t += cf2t2
        self.cf1t += cf1t2
        self.count += count2

        self.last_update = max_ts
        self.recalc_metrics(self.last_update)

        self.mc_history.extend(mc_history2)  # if you have duplicates, there is something wrong
        self.mc_data.extend(mc_data2)
        #assert len(self.mc_data) == self.count # doesn't hold for subtraction
        #if self.l == 0: # no aging -> mean has to be actual data mean
        #print(self.mean, np.mean(self.mc_data, axis=0))
        # assert np.allclose(self.mean, np.mean(self.mc_data, axis=0))

    def insert_one(self, instance, timestamp):
        n2 = 1
        mc_history2 = []
        mc_data2 = [instance]
        cf2x2 = []
        cf1x2 = []
        cf2t2 = timestamp ** 2
        cf1t2 = timestamp
        for d in range(len(instance)):
            cf2x2.append(instance[d] ** 2)
            cf1x2.append(instance[d])
        instance_dist = utils.distance_calc(instance, self.mean, self.dist)
        #print(self.mc_id, "inserting", instance_dist)
        self.insert(n2=n2, count2=n2, cf2x2=cf2x2, cf1x2=cf1x2, cf2t2=cf2t2, cf1t2=cf1t2, dist_sum2=instance_dist,
                    max_dist2=instance_dist, timestamp=timestamp, mc_history2=mc_history2, mc_data2=mc_data2, inb2=None)

    def merge(self, mc2):
        n2 = mc2.n
        count2 = mc2.count
        mc_history2 = mc2.mc_history
        mc_data2 = mc2.mc_data
        cf2x2 = copy.deepcopy(mc2.cf2x)
        cf1x2 = copy.deepcopy(mc2.cf1x)
        cf2t2 = mc2.cf2t
        cf1t2 = mc2.cf1t
        timestamp = mc2.last_update
        #print(self.mc_id, mc2.mc_id, "merging", mc2.dist_sum)
        self.insert(n2=n2, count2=count2, cf2x2=cf2x2, cf1x2=cf1x2, cf2t2=cf2t2, cf1t2=cf1t2, dist_sum2=mc2.dist_sum,
                    max_dist2=mc2.max_dist, timestamp=timestamp, mc_history2=mc_history2, mc_data2=mc_data2, inb2=mc2.inb)

    def subtract(self, mc2):
        n2 = -1 * mc2.n
        count2 = -1 * mc2.count
        mc_history2 = mc2.mc_history
        mc_data2 = []

        old_len = len(self.mc_data)
        prior_len = len(mc2.mc_data)
        mc_data_strs = [str(mc_dat.tolist()) for mc_dat in self.mc_data]
        uniques, indices = np.unique(mc_data_strs, return_index=True)
        uniq_dict = dict(zip(uniques, indices))
        for mc_dat2 in mc2.mc_data:
            mc_data_strs.remove(str(mc_dat2.tolist()))
        self.mc_data = [self.mc_data[uniq_dict[key]] for key in mc_data_strs]

        new_len = len(self.mc_data)
        assert old_len - prior_len == new_len

        cf2x2 = -1 * np.array(mc2.cf2x)
        cf1x2 = -1 * np.array(mc2.cf1x)
        cf2t2 = -1 * mc2.cf2t
        cf1t2 = -1 * mc2.cf1t

        dist_sum2 = -1 * mc2.dist_sum
        max_dist2 = 0 # can't subtract max_dist

        #print(cf2x2, cf1x2, cf2t2, cf1t2)
        timestamp = mc2.last_update
        self.insert(n2=n2, count2=count2, cf2x2=cf2x2, cf1x2=cf1x2, cf2t2=cf2t2, cf1t2=cf1t2, dist_sum2=dist_sum2,
                    max_dist2=max_dist2, timestamp=timestamp, mc_history2=mc_history2, mc_data2=mc_data2, inb2=None)

    def get_dict(self):
        dic = {}
        dic['mc_id'] = self.mc_id
        dic['mc_history'] = self.mc_history
        dic['cf2x'] = self.cf2x
        dic['cf1x'] = self.cf1x
        dic['cf2t'] = self.cf2t
        dic['cf1t'] = self.cf1t
        dic['n'] = self.n
        dic['last_update'] = self.last_update
        dic['count'] = self.count
        dic['mean'] = self.mean
        dic['stdev'] = self.stdev
        dic['boundary'] = self.get_mc_boundary()
        dic['relevance_stamp'] = self.relevance_stamp
        return dic

    def get_distance(self, pos):
        return utils.distance_calc(self.mean, pos, dist=self.dist)

    def recalc_metrics(self, timestamp):
        self.mean = np.array(self.cf1x) / self.n
        self.stdev = ((np.array(self.cf2x) / self.n) - (np.array(self.cf1x) / self.n) ** 2) ** 0.5
        if self.count < 1:
            self.relevance_stamp = 0
        elif self.count < 2 * self.m:
            self.relevance_stamp = self.cf1t / self.count
        else:
            time_mean = self.cf1t / self.count
            time_std = ((self.cf2t / self.count) - (self.cf1t / self.count) ** 2) ** 0.5
            ppf = 1 - (self.m / (2.0 * self.count))
            #https://stackoverflow.com/questions/65988123/how-to-compute-the-percentiles-from-a-normal-distribution-in-python
            dist = stats.norm(loc=time_mean, scale=time_std)
            self.relevance_stamp = dist.ppf(ppf)
        self.metric_update = timestamp
        assert self.metric_update == self.last_update

    def __str__(self):
        return str(self.get_dict())


from pprint import pprint
import matplotlib.pyplot as plt
import matplotlib.patches as ptc

if __name__ == '__main__':

    stream, labels = load_data("complex9")  #[[0],[1],[3],[7],[8],[9]]
    ts = list(range(len(stream)))
    make_fig = True
    clustream = INBClustream(max_mc=100, init_num=200, verbose=False, minc = 10, threshold=0.8)
    start = default_timer()
    for i in range(len(stream)):
        nmc_id, event_log = clustream.learn_one(stream[i], ts[i])
        print(i, event_log)
        mcs = clustream.get_summary()
        if i > 100 and make_fig:
            merge_id = None
            if "merge" in event_log:
                event_log_split = event_log.split(";")
                for event in event_log_split:
                    if "merge" in event:
                        merge_id = event.split(" ")[1]

            plt.figure(figsize=(8, 8))
            batch_start = max(0, i + 1 - 500)
            for mc_id, mc in mcs.items():
                #print(mc.mean)
                mc_patch = ptc.Circle((float(mc.mean[0]), float(mc.mean[1])), mc.get_mc_boundary(), alpha=0.4,
                                      color="lightgrey")
                plt.scatter(x=mc.mean[0], y=mc.mean[1], c=mc_id, alpha=1, s=100)
                plt.gca().add_patch(mc_patch)
                if merge_id is not None:
                    if int(merge_id) == int(mc_id):
                        #print("merged")
                        plt.scatter(x=mc.mean[0], y=mc.mean[1], c="pink", alpha=1, marker="x", s=150)
            plt.scatter(x=np.array(stream)[batch_start:i + 1][:, 0], y=np.array(stream)[batch_start:i + 1][:, 1],
                        cmap=plt.get_cmap("jet"), c=labels[batch_start:i + 1], s=10)
            plt.scatter(x=np.array(stream)[i:i + 1][:, 0], y=np.array(stream)[i:i + 1][:, 1], c="pink", s=25)
            plt.savefig(f"test_figures/clustream/complex9_clustream_{i}.png", bbox_inches='tight')
            plt.close()
    final_time_own = default_timer() - start
