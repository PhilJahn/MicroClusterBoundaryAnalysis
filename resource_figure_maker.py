import numpy as np
from matplotlib import pyplot as plt

def make_resource_figure(resource_type, scaling_type):
    seeds = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
# https://stackoverflow.com/questions/57153428/r-plot-color-combinations-that-are-colorblind-accessible
    #"#88CCEE", "#CC6677", "#DDCC77", "#117733", "#332288", "#AA4499", #44AA99", "#999933", "#882255", "#661100", "#6699CC", "#888888"
    colors = {}
    colors["average_distance"] = "black"
    colors["normed_deviation"] = "#88CCEE"
    colors["max_deviation"] = "#CC6677"
    colors["average_deviation"] = "#DDCC77"
    colors["normed_features"] = "#117733"
    colors["closest_mc"] = "#332288"
    colors["fixed"] = "#AA4499"
    colors["average_distance_10"] = "#44AA99"
    colors["average_distance_100"] = "#999933"
    colors["average_distance_1000"] = "#882255"
    colors["latest_avg"] = "#661100"
    colors["weighted_update"] = "#6699CC"


    boundary_types = ["average_distance", "normed_deviation", "max_deviation", "average_deviation", "normed_features", "closest_mc", "fixed", "average_distance_10", "average_distance_100", "average_distance_1000", "latest_avg", "weighted_update"]
    if scaling_type == "d":
        max_N = 10000
        qs = [1]
        ns = [10000]
        ds = [2, 3, 4, 5, 8, 10, 15, 20, 25, 35, 50, 75, 100, 150, 200, 250, 500, 750, 1000, 2000, 5000]
    elif scaling_type == "q":
        max_N = 10000
        qs = [1, 2, 3, 5, 10, 25, 50, 75, 100, 200, 500, 750, 1000, 2000, 5000]
        ns = [10000]
        ds = [2]
    elif scaling_type == "n":
        max_N = 10000000
        qs = [1]
        ds = [2]
        virtual_ns_1 = np.linspace(start=3, stop=10, num=8).tolist()
        virtual_ns_2 = np.linspace(start=20, stop=100, num=9).tolist()
        virtual_ns_3 = np.linspace(start=200, stop=1000, num=9).tolist()
        virtual_ns_4 = np.linspace(start=2e3, stop=1e4, num=9).tolist()
        virtual_ns_5 = np.linspace(start=2e4, stop=1e5, num=9).tolist()
        virtual_ns_6 = np.linspace(start=2e5, stop=1e6, num=9).tolist()
        virtual_ns_7 = np.linspace(start=2e6, stop=1e7, num=9).tolist()

        virtual_ns = virtual_ns_1
        virtual_ns.extend(virtual_ns_2)
        virtual_ns.extend(virtual_ns_3)
        virtual_ns.extend(virtual_ns_4)
        virtual_ns.extend(virtual_ns_5)
        virtual_ns.extend(virtual_ns_6)
        virtual_ns.extend(virtual_ns_7)
        ns = virtual_ns

    resources = {}
    for boundary_type in boundary_types:
        resources[boundary_type] = {}
        for q in qs:
            resources[boundary_type][q] = {}
            for d in ds:
                resources[boundary_type][q][d] = {}
                try:
                    for seed in seeds:
                        try:
                            if "mem" == resource_type:
                                vals = np.load(f"resource_eval/mems_{boundary_type}_{q}_{d}_{max_N}_{seed}.npy", allow_pickle=True).item()
                            else:
                                vals = np.load(f"resource_eval/runtimes_{boundary_type}_{q}_{d}_{max_N}_{seed}.npy", allow_pickle=True).item()

                            for n in ns:
                                if n not in resources[boundary_type][q][d].keys():
                                    resources[boundary_type][q][d][n] = [vals[n]]
                                else:
                                    resources[boundary_type][q][d][n].append(vals[n])
                        except:
                            print(f"Could not find {boundary_type}_{q}_{d}_{max_N}_{seed}")

                    for n in ns:
                        full_store = resources[boundary_type][q][d][n]
                        mean_store = np.mean(full_store)
                        std_store = np.std(full_store)

                        resources[boundary_type][q][d][n] = (mean_store, std_store)
                except:
                    print(f"Could not find {boundary_type}_{q}_{d}_{max_N}_{seed}")

    print(resources)
    plt.rcParams.update({'font.size': 35})
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    # https://phyletica.org/matplotlib-fonts/
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    plt.figure(figsize=(15, 5))
    if scaling_type == "d":
        plt.xlabel("Dimensionality")
    elif scaling_type == "q":
        plt.xlabel("Number of MCs")
    else:
        plt.xlabel("Size of MC")

    if resource_type == "mem":
        plt.ylabel("Memory usage\n(in Bytes)")
    elif resource_type == "runtime":
        plt.ylabel("Runtime\n(in milliseconds)")

    for boundary_type in boundary_types:

        if boundary_type in resources.keys():
            mean_vals = []
            std_vals = []

            for q in qs:
                if q in resources[boundary_type].keys():
                    for d in ds:
                        if d in resources[boundary_type][q].keys():
                            for n in ns:
                                if n in resources[boundary_type][q][d].keys():
                                    val_pair = resources[boundary_type][q][d][n]
                                    print(val_pair)
                                    mean_vals.append(val_pair[0])
                                    std_vals.append(val_pair[1])

            if scaling_type == "d":
                scaling_keys = ds
            elif scaling_type == "q":
                scaling_keys = qs
            else:
                scaling_keys = ns

            mean_vals = np.array(mean_vals)
            std_vals = np.array(std_vals)

            print(mean_vals)
            print(std_vals)

            plt.plot(scaling_keys[:len(mean_vals)], mean_vals, label=boundary_type, color=colors[boundary_type], lw=3)
            plt.scatter(scaling_keys[:len(mean_vals)], mean_vals, color=colors[boundary_type])
            plt.fill_between(scaling_keys[:len(mean_vals)], mean_vals+std_vals, mean_vals-std_vals, alpha=0.25, color=colors[boundary_type])


    plt.xscale("log")
    plt.yscale("log")
    #plt.legend()
    plt.savefig(f"figures/{resource_type}_{scaling_type}.pdf", bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(15, 8))
    boundary_types = ["average_distance", "normed_deviation", "max_deviation", "average_deviation", "normed_features", "closest_mc", "fixed", "average_distance_10", "average_distance_100", "average_distance_1000", "latest_avg", "weighted_update"]
    boundary_names = {}
    boundary_names["average_distance"] = "ADB ($|W|=$ all)"
    boundary_names["normed_deviation"] = "Post-Norm"
    boundary_names["max_deviation"] = "Post-Max"
    boundary_names["average_deviation"] = "Post-Avg"
    boundary_names["normed_features"] = "Pre-Norm"
    boundary_names["latest_avg"] = "IADB"
    boundary_names["closest_mc"] = "CMCD"
    boundary_names["fixed"] = "Fixed Value"
    boundary_names["weighted_update"] = "WUB"
    boundary_names["average_distance_10"] = "ADB ($|W|=$ 10)"
    boundary_names["average_distance_100"] = "ADB ($|W|=$ 100)"
    boundary_names["average_distance_1000"] = "ADB ($|W|=$ 1000)"

    for key in boundary_types:
        plt.plot(0, 1000, label=boundary_names[key], color=colors[key], lw=8)
    plt.legend(framealpha=1.0, edgecolor="black", ncols=2)
    plt.axis("off")
    plt.savefig("figures/resource_legend.pdf", bbox_inches='tight')
    plt.show()



    #np.load(f"resource_eval/mems_{boundary_type}_{q}_{d}_{max_N}_{seed}.npy")
    #np.load(f"resource_eval/runtimes_{boundary_type}_{q}_{d}_{max_N}_{seed}.npy")

if __name__ == "__main__":
    make_resource_figure("mem", "d")
    make_resource_figure("mem", "n")
    make_resource_figure("runtime", "d")
    make_resource_figure("runtime", "n")
    make_resource_figure("runtime", "q")
