import math
from copy import copy, deepcopy

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sympy import false

import utils
from boundary_handler import get_boundary
from datahandler import load_data


class DenStream:

    # init_num: initialization number
    # mu: minPts/mu, weight required for core micro-clusters
    # beta: beta, ratio of weight required for potential core micro-clusters
    # epsilon: epsilon: maximum radius/boundary value
    # b: base value for aging function: 2 in DenStream
    # l: lambda: exponent for aging function (*-1)
    # stream_speed: number of instances per timestamp
    # distance: mostly only support Euclidean distance
    # boundary_type: boundary method to use for micro-cluster boundaries


    def __init__(self, init_num: int = 1000, mu: int = 10, beta: float = 0.2, epsilon: float = 16.0, b=2,
                 l: float = 0.25, stream_speed: int = 1000, distance="euclidean",
                 boundary_type="normed_features", verbose=False):
        super().__init__()
        self.t = 0
        self.d_ctr = -1
        self.verbose = verbose
        self.mc_id = 0
        self.stream_speed = stream_speed
        self.init_num = init_num
        self.init_storage = []
        self.init_timestamps = []
        self.initialized = False

        self.distance = distance

        if not (1 >= beta > 0):
            raise ValueError("beta must be between 0 and 1")
        if not (mu * beta > 1):
            raise ValueError("mu * beta must be more than 1")

        self.epsilon = epsilon
        self.mu = mu

        self.beta = beta
        self.l = l
        self.b = b
        self.boundary_type = boundary_type

        self.pmcs = {}
        self.omcs = {}
        self.mc_pos = {}

        self.fading_time = math.ceil(1 / l * math.log((beta * mu / (beta * mu - 1)), b))

        self.data_storage = []
        self.init_labels = []

        #print(self.fading_time)

    def initialization(self):
        # DBSCAN not needed for actual intialization, just range NNs
        _, eps_nns = NearestNeighbors(radius=self.epsilon).fit(self.init_storage).radius_neighbors(
            self.init_storage, radius=self.epsilon)

        #dist_nn2, _ = NearestNeighbors(radius=self.epsilon, n_neighbors=2).fit(self.init_storage).kneighbors(self.init_storage, return_distance=True)
        ##print(dist_nn2)
        #

        # print(eps_nns)
        indices = list(range(len(self.init_storage)))
        sizes = {}
        eps_nns_list = []
        self.init_labels = [-1] * len(self.data_storage)
        for i in range(len(eps_nns)):
            sizes[i] = len(eps_nns[i])
            eps_nns_list.append(sorted(eps_nns[i].tolist()))

        #print(sizes)

        #print(sizes)
        max_nn = max(sizes.values())
        #print(self.beta * self.mu)
        while (max_nn > self.beta * self.mu):
            mc_instances = []
            mc_timestamps = []
            mc_indices = []
            for i in range(len(eps_nns)):
                if len(eps_nns_list[i]) == max_nn:
                    cur_nns = copy(eps_nns_list[i])
                    #print(cur_nns)
                    #print(indices)
                    for nn in cur_nns:
                        mc_instances.append(self.init_storage[nn])
                        mc_indices.append(nn)
                        mc_timestamps.append(self.init_timestamps[nn])
                        for nn_nn in copy(eps_nns_list[nn]):
                            # print("remove", nn, "in", nn_nn)
                            # print(eps_nns_list[nn_nn])
                            eps_nns_list[nn_nn].remove(nn)
                            sizes[nn_nn] -= 1
                            if nn_nn != nn:
                                eps_nns_list[nn].remove(nn_nn)
                                sizes[nn] -= 1
                        indices.remove(nn)
                    new_mc = self.make_mc(mc_instances[0], mc_timestamps[0], mc_indices[0])
                    new_mc_id = new_mc.mc_id
                    self.init_labels[mc_indices[0]] = new_mc_id
                    for j in range(1, len(mc_instances)):
                        instance = mc_instances[j]
                        #assert np.allclose(instance, self.data_storage[mc_indices[j]])
                        cf1, cf2, w = instance_to_denstream_features(instance)
                        new_mc.insert(cf1, cf2, w, instance, mc_timestamps[j], mc_indices[j])
                        #assert self.assignment_id[mc_indices[j]] == -1
                        self.init_labels[mc_indices[j]] = new_mc_id
                    if new_mc.status == "outlier":
                        self.omcs[new_mc.mc_id] = new_mc
                        self.mc_pos[new_mc.mc_id] = new_mc.mean
                    else:
                        self.pmcs[new_mc.mc_id] = new_mc
                        self.mc_pos[new_mc.mc_id] = new_mc.mean
                    break
            max_nn = max(sizes.values())
        cur_label = -1
        for i in range(len(self.init_labels)):
            if self.init_labels[i] == -1:
                self.init_labels[i] = cur_label
                cur_label -= 1
        self.initialized = True

    def learn_one(self, x, t: int = None):
        self.d_ctr += 1
        if self.stream_speed is not None:
            self.t = self.d_ctr // self.stream_speed
        elif t is not None:
            self.t = t
        event_log = ""
        x = np.array(x)

        self.data_storage.append(x)
        #assert self.d_ctr == len(self.data_storage) - 1
        if not self.initialized:
            if len(self.init_storage) < self.init_num:
                self.init_storage.append(x)
                self.init_timestamps.append(self.t)
            if len(self.init_storage) == self.init_num:
                self.initialization()
                return -1, "initialized;"
            else:
                return -1, "initialization;"
        else:
            nn_pmc = self.find_closest_mc(x, True)

            can_pmc_insert = False
            pmc_boundary = None
            if nn_pmc is not None:
                can_pmc_insert, pmc_boundary = nn_pmc.potentially_insert(x, self.d_ctr, self.t)
            if not can_pmc_insert:
                nn_omc = self.find_closest_mc(x, False)

                can_omc_insert = False
                omc_boundary = None
                if nn_omc is not None:
                    can_omc_insert, omc_boundary = nn_omc.potentially_insert(x, self.d_ctr, self.t)

                if not can_omc_insert:
                    new_omc = self.make_mc(x, self.t, self.d_ctr)
                    new_omc_id = new_omc.mc_id
                    self.omcs[new_omc_id] = new_omc
                    mc_id = new_omc_id
                    self.update_mc_pos(new_omc)
                    #self.assignment_id.append(mc_id)
                    event_log += "new O" + str(new_omc_id) + ";"
                else:
                    nn_omc_id = nn_omc.mc_id
                    mc_id = nn_omc_id
                    self.update_mc_pos(nn_omc)
                    #self.assignment_id.append(mc_id)
                    event_log += f"insert O{nn_omc_id} ({omc_boundary});"
                    nn_omc.calc_status(self.t)
                    if nn_omc.status != "outlier":
                        self.pmcs[nn_omc_id] = self.omcs.pop(nn_omc_id)
                        event_log += "upgrade O" + str(nn_omc_id) + ";"
            else:
                mc_id = nn_pmc.mc_id
                self.update_mc_pos(nn_pmc)
                event_log += f"insert P{mc_id} ({pmc_boundary});"
                #self.assignment_id.append(mc_id)
        #assert len(self.assignment_id) == len(self.data_storage)
        if self.t % self.fading_time == 0:
            #print("here")
            if self.stream_speed is None or (self.d_ctr + 1) % self.stream_speed == 0:
                #print("check time")
                del_pmc_ids = []
                for pmc_id, pmc in self.pmcs.items():
                    pmc.calc_status(self.t)
                    #print(pmc)
                    if pmc.status == "outlier":
                        del_pmc_ids.append(pmc_id)
                        event_log += "delete P" + str(pmc_id) + ";"
                for del_pmc_id in del_pmc_ids:
                    self.pmcs.pop(del_pmc_id)
                    self.mc_pos.pop(del_pmc_id)
                del_omc_ids = []
                for omc_id, omc in self.omcs.items():
                    omc.calc_status(self.t)
                    #print(omc)
                    if omc.status == "outlier":
                        if omc.xi > omc.w:
                            del_omc_ids.append(omc_id)
                            event_log += "delete O" + str(omc_id) + ";"
                    else:
                        del_omc_ids.append(omc_id)
                        self.pmcs[omc_id] = omc
                        event_log += "upgrade O" + str(omc_id) + ";"
                for del_omc_id in del_omc_ids:
                    self.omcs.pop(del_omc_id)
                    self.mc_pos.pop(del_omc_id)
        return mc_id, event_log

    def update_mc_pos(self, updated_mc):
        updated_mc_id = updated_mc.mc_id
        self.mc_pos[updated_mc_id] = updated_mc.mean

    def find_closest_mc(self, pos, pmc=True):
        min_dist = np.inf
        closest_mc = None
        if pmc:
            mcs = self.pmcs.items()
        else:
            mcs = self.omcs.items()
        for mc_id, mc in mcs:
            dist = utils.distance_calc(mc.mean, pos, self.distance)
            #assert np.allclose(self.mc_pos[mc_id], mc.mean)
            if dist < min_dist:
                closest_mc = mc
                min_dist = dist
        return closest_mc

    def learn(self, xs: list, timestamps: list = None):
        mc_ids = []
        event_logs = []
        for i in range(len(xs)):
            mc_id, event_log = self.learn_one(xs[i], timestamps[i])
            mc_ids.append(mc_id)
            event_logs.append(event_log)
        return mc_ids, event_logs

    def make_mc(self, instance, timestamp, index, mc_id=None):
        if mc_id is None:
            mc_id = self.mc_id
        #assert mc_id not in self.omcs.keys()
        #assert mc_id not in self.pmcs.keys()
        # only one instance -> full weight
        mc = DenStreamMicroCluster(handler=self, mc_id=mc_id, timestamp=timestamp, instance=instance, index=index,
                                   epsilon=self.epsilon, beta=self.beta, mu=self.mu,
                                   l=self.l, b=self.b, dist=self.distance, boundary_type=self.boundary_type)
        self.mc_id += 1
        return mc

    def get_summary(self):
        return {"pmcs": self.pmcs, "omcs": self.omcs}


class DenStreamMicroCluster:
    def __init__(self, handler, mc_id, instance, timestamp, index, epsilon, beta, mu, l, b, dist, boundary_type):
        self.cf1, self.cf2, self.w = instance_to_denstream_features(instance)
        self.mc_id = mc_id
        self.timestamp = timestamp
        self.creation_timestamp = timestamp
        self.dist_sum = 0
        self.max_dist = 0
        self.xi = 1
        self.mc_data_indices = [index]
        self.mc_data_ts = [timestamp]
        self.mc_data_weights = [float(self.w)]
        self.count = 1

        # hyperparameters
        self.epsilon = epsilon
        self.beta = beta
        self.mu = mu
        self.l = l
        self.b = b
        self.dist = dist
        self.boundary_type = boundary_type
        self.status = None
        #print(self.beta, self.mu, self.l, self.b, self.epsilon)
        self.fading_time = math.ceil(1 / l * math.log((beta * mu / (beta * mu - 1)), b))

        #helper
        self.check_time = timestamp
        self.calc_status(self.timestamp)
        self.handler = handler

        #metrics
        #print(self.cf1)
        self.mean = np.array(self.cf1) / self.w

        self.growth = 0.001
        if boundary_type == "update_weight_min":
            self.weight_update_bound = 0.001
        else:
            self.weight_update_bound = epsilon

    def calc_status(self, timestamp):
        if timestamp > self.timestamp:
            dcf_1 = self.b ** (-self.l * (timestamp - self.timestamp))
            for d in range(len(self.cf1)):
                self.cf1[d] = dcf_1 * self.cf1[d]
                self.cf2[d] = dcf_1 * self.cf2[d]
            self.w = dcf_1 * self.w
            self.mc_data_weights = (np.array(self.mc_data_weights) * dcf_1).tolist()
            self.timestamp = timestamp
            self.calc_xi()
        if self.w >= self.mu:
            self.status = "dense"
        elif self.w >= self.mu * self.beta:
            self.status = "potential"
        else:
            self.status = "outlier"
        self.check_time = timestamp

    def get_dict(self):
        dic = {}
        dic['mc_id'] = self.mc_id
        dic['cf1'] = self.cf1
        dic['cf2'] = self.cf2
        dic['w'] = self.w
        dic['timestamp'] = self.timestamp
        dic['creation_timestamp'] = self.creation_timestamp
        dic['boundary'] = self.get_radius()
        dic['mean'] = self.mean
        dic['epsilon'] = self.epsilon
        dic['beta'] = self.beta
        dic['mu'] = self.mu
        dic['l'] = self.l
        dic['b'] = self.b
        dic['status'] = self.status
        dic['xi'] = self.xi
        dic['mc_data_indices'] = self.mc_data_indices
        dic['mc_data_ts'] = self.mc_data_ts
        dic['mc_data_weights'] = self.mc_data_weights
        dic['count'] = self.count
        return dic

    def potentially_insert(self, instance, index, timestamp2):
        max_ts = max(self.timestamp, timestamp2)
        dcf_1 = self.b ** (-self.l * (max_ts - self.timestamp))
        dcf_2 = self.b ** (-self.l * (max_ts - timestamp2))
        cf12, cf22, w2 = instance_to_denstream_features(instance)
        cf1_test = []
        cf2_test = []
        #print(self.cf1, cf12)
        for d in range(len(cf12)):
            cf1_test.append(dcf_1 * self.cf1[d] + dcf_2 * cf12[d])
            cf2_test.append(dcf_1 * self.cf2[d] + dcf_2 * cf22[d])
        w_test = dcf_1 * self.w + dcf_2 * w2
        mc_data_indices_test = copy(self.mc_data_indices)
        mc_data_indices_test.append(index)
        mc_data_ts_test = copy(self.mc_data_ts)
        mc_data_ts_test.append(timestamp2)
        if max_ts > self.timestamp:
            mc_data_weights_test = (np.array(self.mc_data_weights) * dcf_1).tolist()
        else:
            mc_data_weights_test = copy(self.mc_data_weights)
        mc_data_weights_test.append(dcf_2)
        instance_dist = utils.distance_calc(instance, self.mean, self.dist)
        dist_sum_test = dcf_1 * self.dist_sum + dcf_2 * instance_dist
        max_dist_test = max(self.max_dist, instance_dist)

        #print(dcf_1, "*", self.dist_sum, "/", self.w, "=", self.dist_sum/self.w, "|", dcf_2, "*", instance_dist, "=", dist_sum_test, "/", w_test, "=", dist_sum_test/w_test)

        if self.boundary_type == "latest_max_post" or self.boundary_type == "latest_avg_post":
            instance_dist2 = utils.distance_calc(instance, np.array(cf1_test) / w_test, self.dist)
            max_dist_test = max(self.max_dist, instance_dist2)
            dist_sum_test = dcf_1 * self.dist_sum + dcf_2 * instance_dist2

        if self.boundary_type == "update_weight" or self.boundary_type == "update_weight_min":
            instance_dist2 = utils.distance_calc(instance, np.array(cf1_test) / w_test, self.dist)
            weight_update_bound_test = max(self.growth, self.weight_update_bound + (
                        ((2 * instance_dist2 / self.weight_update_bound) - 1) * self.growth))
            #print(self.weight_update_bound, weight_update_bound_test)
        else:
            weight_update_bound_test = None

        #print(self.timestamp, timestamp2, mc_data_ts_test)

        #weights_alt = [self.b ** (-self.l * (max_ts-np.array(mc_data_ts_test)))]
        # print(mc_data_weights_test)
        # print(weights_alt)

        radius_test = self.get_potential_radius(cf1_test=cf1_test, cf2_test=cf2_test, w_test=w_test,
                                                weight_update_bound=weight_update_bound_test,
                                                dist_sum_test=dist_sum_test, max_dist_test=max_dist_test,
                                                indices_test=mc_data_indices_test, weights_test=mc_data_weights_test)
        if radius_test <= self.epsilon:
            self.cf1 = cf1_test
            self.cf2 = cf2_test
            self.w = w_test
            self.timestamp = max_ts
            self.calc_xi()
            self.mean = np.array(self.cf1) / self.w
            self.calc_status(max_ts)
            self.count += 1
            self.mc_data_indices = mc_data_indices_test
            self.mc_data_ts = mc_data_ts_test
            self.mc_data_weights = mc_data_weights_test
            self.dist_sum = dist_sum_test
            self.max_dist = max_dist_test
            self.weight_update_bound = weight_update_bound_test
            #assert (self.count == len(self.mc_data_indices))
            return True, radius_test
        else:
            return False, radius_test


    def get_radius(self):
        return self.get_boundary(self.boundary_type)

    def get_boundary(self, boundary_type):
        if self.count <= 1:
            return 0
        elif self.count > 1:
            mc_pos = self.handler.mc_pos
            cf2 = np.array(self.cf2)
            cf1 = np.array(self.cf1)
            n = self.w
            dist_sum = self.dist_sum
            max_dist = self.max_dist

            if boundary_type in ["last_10_max", "last_10_avg", "max_distance", "unweighted_avg_distance",
                                      "weighted_avg_distance"]:
                data = np.array(self.handler.data_storage)[np.array(self.mc_data_indices)]
            else:
                data = None
            radius = get_boundary(boundary_type, direction="expansive", mc_id=self.mc_id, cf2=cf2, cf1=cf1, n=n,
                                  data=data, mc_pos=mc_pos, eps=self.epsilon, dist_sum=dist_sum, max_dist=max_dist,
                                  weights=self.mc_data_weights, weight_update=self.weight_update_bound, bypass=False,
                                  distance=self.dist)
            # https://stackoverflow.com/questions/944700/how-to-check-for-nan-values
            if radius < 0 or math.isnan(radius):
                return 0
            else:
                return radius
        else:
            raise ValueError("Negative Count")

    def get_potential_radius(self, cf1_test, cf2_test, w_test, dist_sum_test, max_dist_test, indices_test, weights_test,
                             weight_update_bound):
        cf1_test = np.array(cf1_test)
        cf2_test = np.array(cf2_test)
        #mc_pos_test = deepcopy(self.handler.mc_pos)
        #mc_pos_test[self.mc_id] = cf1_test / w_test
        if self.boundary_type in ["last_10_max", "last_10_avg", "max_distance", "unweighted_avg_distance",
                                  "weighted_avg_distance"]:
            data_test = np.array(self.handler.data_storage)[np.array(indices_test)]
        else:
            data_test = None

        #print(cf1_test)
        #print(w_test)
        #print(data_test)
        #print(weights_test)

        #mean_data = np.average(a=data_test, weights=weights_test, axis=0)
        #print(mean_data, cf1_test/w_test)
        #assert (np.allclose(mean_data, cf1_test / w_test))

        potential_radius = get_boundary(self.boundary_type, direction="expansive", mc_id=self.mc_id, cf2=cf2_test,
                                        cf1=cf1_test, n=w_test, eps=self.epsilon, data=data_test, mc_pos=self.handler.mc_pos,
                                        weights=weights_test, dist_sum=dist_sum_test, max_dist=max_dist_test,
                                        weight_update=weight_update_bound,
                                        bypass=False, distance=self.dist)
        #https://stackoverflow.com/questions/944700/how-to-check-for-nan-values
        if potential_radius < 0 or math.isnan(potential_radius):
            return 0
        else:
            return potential_radius

    def insert(self, cf12, cf22, w2, instance, timestamp2, index):
        max_ts = max(self.timestamp, timestamp2)
        dcf_1 = self.b ** (-self.l * (max_ts - self.timestamp))
        dcf_2 = self.b ** (-self.l * (max_ts - timestamp2))

        for d in range(len(cf12)):
            self.cf1[d] = dcf_1 * self.cf1[d] + dcf_2 * cf12[d]
            self.cf2[d] = dcf_1 * self.cf2[d] + dcf_2 * cf22[d]
        self.w = dcf_1 * self.w + dcf_2 * w2
        if max_ts > self.timestamp:
            self.mc_data_weights = (np.array(self.mc_data_weights) * dcf_1).tolist()

        instance_dist = utils.distance_calc(instance, self.mean, self.dist)
        self.dist_sum = dcf_1 * self.dist_sum + dcf_2 * instance_dist
        self.max_dist = max(self.max_dist, instance_dist)

        if self.boundary_type == "latest_max_post" or self.boundary_type == "latest_avg_post":
            instance_dist2 = utils.distance_calc(instance, np.array(self.cf1) / self.w, self.dist)
            self.max_dist = max(self.max_dist, instance_dist2)
            self.dist_sum = dcf_1 * self.dist_sum + dcf_2 * instance_dist2

        if self.boundary_type == "update_weight" or self.boundary_type == "update_weight_min":
            instance_dist2 = utils.distance_calc(instance, np.array(self.cf1) / self.w, self.dist)
            self.weight_update_bound = max(self.growth, self.weight_update_bound + (
                        ((2 * instance_dist2 / self.weight_update_bound) - 1) * self.growth))
        else:
            self.weight_update_bound = None

        self.timestamp = max_ts
        self.mc_data_indices.append(index)
        self.mc_data_ts.append(timestamp2)
        self.mc_data_weights.append(dcf_2)
        self.count += 1

        self.calc_stats()
        self.calc_status(self.timestamp)

    def calc_stats(self):
        self.mean = np.array(self.cf1) / self.w
        self.calc_xi()

    def calc_xi(self):
        self.xi = (self.b ** (-self.l * (self.timestamp - self.creation_timestamp + self.fading_time)) - 1) / (
                self.b ** (-self.l * self.fading_time) - 1)

    def __str__(self):
        return str(self.get_dict())


def instance_to_denstream_features(instance):
    cf1 = []
    cf2 = []
    w = 1
    for d in range(len(instance)):
        cf1.append(instance[d])
        cf2.append(instance[d] ** 2)
    return cf1, cf2, w


import matplotlib.pyplot as plt
import matplotlib.patches as ptc

if __name__ == "__main__":
    np.set_printoptions(legacy="1.25", precision=10)
    ds = "complex9"
    stream, labels = load_data(ds)
    ts = list(range(len(stream)))
    print(stream.shape)
    denstream = DenStream(epsilon=0.08, mu=10, init_num=100, heuristic=False, stream_speed=100,
                          boundary_type="normed_deviation")
    # assign, report = denstream.learn(stream, ts)
    # pmcs, omcs = denstream.get_summary()
    # print(len(pmcs), len(omcs))
    # for pmc_id, pmc in pmcs.items():
    #     pmc.calc_status(pmc.timestamp)
    #     print(pmc)
    # for omc_id, omc in omcs.items():
    #     omc.calc_status(omc.timestamp)
    #     print(omc)
    # print(report)
    make_fig = False
    for i in range(len(stream)):
        nmc_id, event_log = denstream.learn_one(stream[i], ts[i])
        print(i, event_log)
        summaries = denstream.get_summary()
        pmcs = summaries["pmcs"]
        omcs = summaries["omcs"]
        #print([str(pmc) for pmc in pmcs.values()])
        #print([str(omc) for omc in omcs.values()])
        #assignments = denstream.assignment_id
        # for j in range(len(assignments)):
        #     if assignments[j] in omcs.keys():
        #         assert j in omcs[assignments[j]].mc_data_indices
        #     elif assignments[j] in pmcs.keys():
        #         assert j in pmcs[assignments[j]].mc_data_indices

        #print(denstream.assignment_id)
        if i > 100 and make_fig:
            insert_id = None
            if "insert" in event_log:
                event_log_split = event_log.split(";")
                for event in event_log_split:
                    if "insert" in event:
                        insert_id = event.split(" ")[1]

            plt.figure(figsize=(8, 8))
            batch_start = max(0, i + 1 - 500)
            for mc_id, mc in pmcs.items():
                #print(mc.mean)
                mc_patch = ptc.Circle((float(mc.mean[0]), float(mc.mean[1])), mc.get_radius(), alpha=0.4,
                                      color="lightgrey")
                plt.scatter(x=mc.mean[0], y=mc.mean[1], c="orange", alpha=1, s=100)
                plt.gca().add_patch(mc_patch)
                if insert_id is not None:
                    if int(insert_id[1:]) == int(mc_id):
                        plt.scatter(x=mc.mean[0], y=mc.mean[1], c="pink", alpha=1, marker="x", s=150)
            for mc_id, mc in omcs.items():
                #print(mc.mean)
                mc_patch = ptc.Circle((float(mc.mean[0]), float(mc.mean[1])), mc.get_radius(), alpha=0.4,
                                      color="darkgrey")
                plt.scatter(x=mc.mean[0], y=mc.mean[1], c="blue", alpha=1, s=100)
                plt.gca().add_patch(mc_patch)
                if insert_id is not None:
                    if int(insert_id[1:]) == int(mc_id):
                        plt.scatter(x=mc.mean[0], y=mc.mean[1], c="pink", alpha=1, marker="x", s=150)

            plt.scatter(x=np.array(stream)[batch_start:i + 1][:, 0], y=np.array(stream)[batch_start:i + 1][:, 1],
                        cmap=plt.get_cmap("jet"), c=labels[batch_start:i + 1], s=10)
            plt.scatter(x=np.array(stream)[i:i + 1][:, 0], y=np.array(stream)[i:i + 1][:, 1], c="pink", s=25)
            plt.savefig(f"test_figures/denstream/{ds}_denstream_{i}.png", bbox_inches='tight')
            plt.close()
