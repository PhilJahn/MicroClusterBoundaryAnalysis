import copy
import math
from timeit import default_timer

import numpy as np

import utils
from boundary_handler import get_boundary
from datahandler import load_data
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import scipy.stats as stats


class CluStream:
    # max_mc: q
    # init_num: InitNumber
    # mbf: t
    # delta: delta
    # m: m
    def __init__(self, max_mc: int, mbf: float = 2.0, one_mbf: float = 1.0, m: int = 10,
                 delta: float = 512, eps = 0.16,
                 random_state: int = 0, b=1, l=0, dist="euclidean", boundary_type="normed_deviation",
                 one_boundary_type="closest_mc",
                 window=None, verbose=False):
        super().__init__()
        self.max_mc = max_mc
        self.init_num = max_mc
        self.mbf = mbf
        self.one_mbf = one_mbf
        self.delta = delta
        self.m = m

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
        self.d_ctr = -1
        self.eps = eps
        self.data_storage = []
        #self.assignment_id = []

        self.init_labels = []

    def learn_one(self, x, t: int = None):
        self.d_ctr += 1
        if self.window is not None:
            self.t = self.d_ctr // self.window
        elif t is not None:
            self.t = t
        x = np.array(x)
        event_log = ""
        self.data_storage.append(x)
        assert self.d_ctr == len(self.data_storage) - 1
        if not self.initialized:
            self.init_storage.append(x)
            self.init_timestamps.append(self.t)
            if len(self.init_storage) == self.init_num:
                #self.assignment_id = [-1] * len(self.init_storage)
                if self.init_num <= self.max_mc:  # no need for k-Means if we can just use the instances as initial MCs
                    clustering = list(range(len(self.init_storage)))
                else:
                    kmeans = KMeans(n_clusters=self.max_mc, random_state=self.random_state)
                    clustering = kmeans.fit_predict(self.init_storage)
                for i in range(len(self.init_storage)):
                    if clustering[i] not in self.mcs.keys():
                        assert np.allclose(self.init_storage[i], self.data_storage[i])
                        self.init_mc(self.init_storage[i], self.init_timestamps[i], index=i, mc_id=clustering[i])
                    else:
                        mc = self.mcs[clustering[i]]
                        mc.insert_one(self.init_storage[i], self.init_timestamps[i])
                    mc = self.mcs[clustering[i]]
                    #self.assignment_id[i] = mc.mc_id
                for mc_id, mc in self.mcs.items():
                    assert mc.mc_id == mc_id
                    self.update_mc(mc)
                self.initialized = True
                self.init_labels = clustering
                return -1, "initialized;"
            else:
                return -1, "initialization;"
        else:
            closest_mc_id, nn_dist = self.find_closest_mc_id(x, return_distance=True)
            boundary = self.mcs[closest_mc_id].get_mc_boundary()
            if nn_dist <= boundary:  # within the maximum boundary vs outside of maximum boundary, edge case 0 distance with 0 radius (due to duplicates) produces constant influx of micro-clusters, so interpreted as less and equals for insertion
                self.mcs[closest_mc_id].insert_one(x, self.t, index=self.d_ctr)
                self.update_mc(self.mcs[closest_mc_id])
                if self.verbose:
                    print("insert", closest_mc_id)
                if self.mcs[closest_mc_id].n == 2:
                    event_log = f"insert (one) {closest_mc_id} ({nn_dist:.3f} <= {boundary:.3f});"
                else:
                    event_log = f"insert {closest_mc_id} ({nn_dist:.3f} <= {boundary:.3f});"
                #self.assignment_id.append(closest_mc_id)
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
                new_mc_id = self.init_mc(x, self.t, index=self.d_ctr)
                new_mc = self.mcs[new_mc_id]
                self.update_mc(new_mc)
                event_log += "new " + str(new_mc_id) + ";"
                #self.assignment_id.append(new_mc_id)
                return new_mc_id, event_log

    def update_mc(self, updated_mc):
        updated_mc_id = updated_mc.mc_id
        self.mc_pos[updated_mc_id] = updated_mc.mean

    def delete_mc(self, del_id):
        self.mcs.pop(del_id)
        if del_id in self.mc_pos.keys():
            self.mc_pos.pop(del_id)

    def find_closest_mc_id(self, pos, exclusion=None, return_distance=False):
        #min_dist = np.inf
        #closest_mc_id = None
        if exclusion is None:
            exclusion = []

        id_list = []
        pos_list = []
        for mc_id, mc_pos in self.mc_pos.items():
            if mc_id not in exclusion:
                pos_list.append(mc_pos)
                id_list.append(mc_id)
        dists = utils.distance_calc(pos, np.array(pos_list), dist=self.dist)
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

    def init_mc(self, instance, timestamp, index, mc_id=None):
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
        mc = CluStreamMicroCluster(handler=self, mc_id=mc_id, index = index, cf2x=cf2x, cf1x=cf1x, cf2t=cf2t, cf1t=cf1t, n=1,
                                   t=timestamp, count=1,
                                   m=self.m, mbf=self.mbf, one_mbf=self.one_mbf, b=self.b, l=self.l, eps=self.eps,
                                   dist=self.dist,
                                   boundary_type=self.boundary_type, one_boundary_type=self.one_boundary_type,
                                   data=instance)
        self.mcs[mc_id] = mc
        self.mc_id = max(self.mcs.keys()) + 1
        return mc_id

    def get_summary(self):
        return self.mcs


class CluStreamMicroCluster:
    def __init__(self, handler, mc_id, index, cf2x, cf1x, cf2t, cf1t, n, t, count, m, mbf, one_mbf, b, l, eps, dist,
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

        #helpers
        self.count = count
        self.mc_history = [mc_id]
        self.mc_data_indices = [index]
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

        self.growth = 0.001
        if boundary_type == "update_weight_min":
            self.weight_update_bound = 0.001
        else:
            self.weight_update_bound = eps



    def get_mc_boundary(self):
        if self.count <= 1:
            return self.one_mbf * self.get_boundary(self.one_boundary_type)
        else:
            return self.mbf * self.get_boundary(self.boundary_type)

    def get_boundary(self, boundary_type):
        if self.count >= 0:
            mc_pos = copy.deepcopy(self.handler.mc_pos)
            cf2 = np.array(self.cf2x)
            cf1 = np.array(self.cf1x)
            n = self.n
            dist_sum = self.dist_sum
            max_dist = self.max_dist

            data = np.array(self.handler.data_storage)[np.array(self.mc_data_indices)]
            radius = get_boundary(boundary_type, direction="inclusive", mc_id=self.mc_id, cf2=cf2, cf1=cf1, n=n,
                                  data=data, mc_pos=mc_pos, eps=self.eps, dist_sum=dist_sum, max_dist=max_dist,
                                  weights=np.ones(len(self.mc_data_indices)), weight_update=self.weight_update_bound,
                                  bypass=False, distance=self.dist)
            # https://stackoverflow.com/questions/944700/how-to-check-for-nan-values
            if radius < 0 or math.isnan(radius):
                return 0
            else:
                return radius
        else:
            raise ValueError("Negative Count")

    def insert(self, n2, count2, cf2x2, cf1x2, cf2t2, cf1t2, dist_sum2, max_dist2, timestamp, mc_history2, mc_data_indices2):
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

        # no aging on timestamps
        self.cf2t += cf2t2
        self.cf1t += cf1t2
        self.count += count2

        self.last_update = max_ts
        self.recalc_metrics(self.last_update)

        self.mc_history.extend(mc_history2)  # if you have duplicates, there is something wrong
        self.mc_data_indices.extend(mc_data_indices2)
        #assert len(self.mc_data) == self.count # doesn't hold for subtraction
        #if self.l == 0: # no aging -> mean has to be actual data mean
        #print(self.mean, np.mean(self.mc_data, axis=0))
        # assert np.allclose(self.mean, np.mean(self.mc_data, axis=0))

    def insert_one(self, instance, timestamp, index):
        n2 = 1
        mc_history2 = []
        mc_data_indices2 = [index]
        cf2x2 = []
        cf1x2 = []
        cf2t2 = timestamp ** 2
        cf1t2 = timestamp
        for d in range(len(instance)):
            cf2x2.append(instance[d] ** 2)
            cf1x2.append(instance[d])
        instance_dist = utils.distance_calc(instance, self.mean, self.dist)

        dist_sum_pre = self.dist_sum
        max_dist_pre = max(self.max_dist, instance_dist)

        #print(dcf_1, "*", self.dist_sum, "/", self.w, "=", self.dist_sum/self.w, "|", dcf_2, "*", instance_dist, "=", dist_sum_test, "/", w_test, "=", dist_sum_test/w_test)


        #print(self.mc_id, "inserting", instance_dist)
        self.insert(n2=n2, count2=n2, cf2x2=cf2x2, cf1x2=cf1x2, cf2t2=cf2t2, cf1t2=cf1t2, dist_sum2=instance_dist,
                    max_dist2=instance_dist, timestamp=timestamp, mc_history2=mc_history2,
                    mc_data_indices2=mc_data_indices2)

        if self.boundary_type == "update_weight" or self.boundary_type == "update_weight_min":
            instance_dist2 = utils.distance_calc(instance, np.array(self.cf1x) / self.n, self.dist)
            self.weight_update_bound = max(self.growth, self.weight_update_bound + (
                        ((2 * instance_dist2 / self.weight_update_bound) - 1) * self.growth))

        if self.boundary_type == "latest_max_post" or self.boundary_type == "latest_avg_post":
            instance_dist2 = utils.distance_calc(instance, np.array(self.cf1x) / self.n, self.dist)
            self.max_dist = max(self.max_dist, instance_dist2)
            self.dist_sum = self.dist_sum + instance_dist2
            #print(self.weight_update_bound, weight_update_bound_test)

    def merge(self, mc2):
        n2 = mc2.n
        count2 = mc2.count
        mc_history2 = mc2.mc_history
        mc_data_indices2 = mc2.mc_data_indices
        cf2x2 = copy.deepcopy(mc2.cf2x)
        cf1x2 = copy.deepcopy(mc2.cf1x)
        cf2t2 = mc2.cf2t
        cf1t2 = mc2.cf1t
        timestamp = mc2.last_update
        weighted_update_bound2 = mc2.weight_update_bound

        self.weight_update_bound = max(weighted_update_bound2, self.weight_update_bound) # undefined, use max.

        #print(self.mc_id, mc2.mc_id, "merging", mc2.dist_sum)
        self.insert(n2=n2, count2=count2, cf2x2=cf2x2, cf1x2=cf1x2, cf2t2=cf2t2, cf1t2=cf1t2, dist_sum2=mc2.dist_sum,
                    max_dist2=mc2.max_dist, timestamp=timestamp, mc_history2=mc_history2, mc_data_indices2=mc_data_indices2)
 # no clear defintion

    def subtract(self, mc2):
        n2 = -1 * mc2.n
        count2 = -1 * mc2.count
        #mc_history2 = mc2.mc_history
        mc_data_indices2 = []

        old_len = len(self.mc_data_indices)
        prior_len = len(mc2.mc_data_indices)
        #uniques, indices = np.unique(mc_data_strs, return_index=True)
        for mc_data_index in mc2.mc_data_indices:
            self.mc_data_indices.remove(mc_data_index)

        new_len = len(self.mc_data_indices)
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
                    max_dist2=max_dist2, timestamp=timestamp, mc_history2=[], mc_data_indices2=mc_data_indices2)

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
        dic['mc_data_indices'] = self.mc_data_indices
        return dic

    def get_distance(self, pos):
        return utils.distance_calc(self.mean, pos, dist=self.dist)

    def recalc_metrics(self, timestamp):
        if self.n > 0:
            self.mean = np.array(self.cf1x) / self.n
            var = ((np.array(self.cf2x) / self.n) - (np.array(self.cf1x) / self.n) ** 2)
            #print(var)
            var = np.where(np.isclose(var, 0), 0, var)
            #print(var)
            self.stdev = var ** 0.5
        else:
            self.mean = np.nan
            self.stdev = np.nan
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
    clustream = CluStream(max_mc=100, init_num=1000, verbose=False, boundary_type="normed_features")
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
