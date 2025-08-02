import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)


import pandas as pd
import numpy as np
import threading
import multiprocessing
import time

# ======================== GLOBAL HELPER FUNCTIONS ========================

def sort_chunk(chunk):
    return chunk.sort_values(by='trip_duration')

def filter_chunk(chunk):
    return chunk[chunk['trip_duration'] > 1000]

def format_seconds(s):
    return f"{s:.6f}"

# ======================== SEQUENTIAL ========================

def sequential_sort(data):
    return data.sort_values(by='trip_duration')

def sequential_filter(data):
    return data[data['trip_duration'] > 1000]

# ======================== THREADING ========================

def threaded_sort(data):
    chunks = np.array_split(data, 8)
    output = [None] * 8
    threads = []
    def sort_chunk_thread(chunk, output, i):
        output[i] = chunk.sort_values(by='trip_duration')
    for i in range(8):
        t = threading.Thread(target=sort_chunk_thread, args=(chunks[i], output, i))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    return pd.concat(output)

def threaded_filter(data):
    chunks = np.array_split(data, 8)
    output = [None] * 8
    threads = []
    def filter_chunk_thread(chunk, output, i):
        output[i] = chunk[chunk['trip_duration'] > 1000]
    for i in range(8):
        t = threading.Thread(target=filter_chunk_thread, args=(chunks[i], output, i))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    return pd.concat(output)

# ======================== MULTIPROCESSING ========================

def mp_sort(data):
    chunks = np.array_split(data, 4)
    with multiprocessing.Pool(4) as pool:
        result = pool.map(sort_chunk, chunks)
    return pd.concat(result)

def mp_filter(data):
    chunks = np.array_split(data, 4)
    with multiprocessing.Pool(4) as pool:
        result = pool.map(filter_chunk, chunks)
    return pd.concat(result)

# ======================== BENCHMARK ========================

def benchmark_all(data):
    results = {}

    # Sequential
    start = time.time()
    sequential_sort(data)
    results['seq_sort'] = time.time() - start

    start = time.time()
    sequential_filter(data)
    results['seq_filter'] = time.time() - start

    # Threading
    start = time.time()
    threaded_sort(data)
    results['thread_sort'] = time.time() - start

    start = time.time()
    threaded_filter(data)
    results['thread_filter'] = time.time() - start

    # Multiprocessing
    start = time.time()
    mp_sort(data)
    results['mp_sort'] = time.time() - start

    start = time.time()
    mp_filter(data)
    results['mp_filter'] = time.time() - start

    return results

# ======================== MAIN ========================

if __name__ == '__main__':
    multiprocessing.freeze_support()  # for Windows

    df = pd.read_csv('train.csv', usecols=['trip_duration'])

    data_sizes = {
        "25%": df.iloc[:len(df)//4].copy(),
        "50%": df.iloc[:len(df)//2].copy(),
        "75%": df.iloc[:(len(df)*3)//4].copy(),
        "100%": df.copy()
    }

    print("============== Dataset Preview ==============")
    for label, d in data_sizes.items():
        print(f"\n============== PROCESSING {label} OF DATA ==============")
        print(f"Current dataset size: {len(d):,} records")

    all_results = {}
    print("\n=================== SEPARATED PERFORMANCE COMPARISON TABLE ===================")

    # Sorting
    print("\n=== SORTING PERFORMANCE (seconds) ===")
    print(f"{'':<12} {'Sequential':<12} {'Thread':<12} {'Multiprocessing'}")
    for label, data in data_sizes.items():
        res = benchmark_all(data)
        all_results[label] = res
        print(f"{label:<12} {res['seq_sort']:<12.6f} {res['thread_sort']:<12.6f} {res['mp_sort']:.6f}")

    print("\nFormatted Sorting Table:")
    print("------------------------------------------------------------")
    print(f"{'Data Size':<10} {'Sequential':<12} {'Thread':<12} {'Multiprocessing'}")
    for label in data_sizes.keys():
        res = all_results[label]
        print(f"{label:<10} {format_seconds(res['seq_sort']):<12} {format_seconds(res['thread_sort']):<12} {format_seconds(res['mp_sort'])}")

    # Filtering
    print("\n=== FILTERING PERFORMANCE (seconds) ===")
    print(f"{'':<12} {'Sequential':<12} {'Thread':<12} {'Multiprocessing'}")
    for label in data_sizes.keys():
        res = all_results[label]
        print(f"{label:<12} {res['seq_filter']:<12.6f} {res['thread_filter']:<12.6f} {res['mp_filter']:.6f}")

    print("\nFormatted Filtering Table:")
    print("------------------------------------------------------------")
    print(f"{'Data Size':<10} {'Sequential':<12} {'Thread':<12} {'Multiprocessing'}")
    for label in data_sizes.keys():
        res = all_results[label]
        print(f"{label:<10} {format_seconds(res['seq_filter']):<12} {format_seconds(res['thread_filter']):<12} {format_seconds(res['mp_filter'])}")

    # Combined
    print("\n=== COMBINED TABLE FOR EXAM REPORT ===")
    print(f"{'Data Size %':<12} {'Sequential (s)':<25} {'Threaded (s)':<25} {'Multiprocessing (s)'}")
    print(f"{'':<12} {'Sort':<12} {'Filter':<12} {'Sort':<12} {'Filter':<12} {'Sort':<12} {'Filter'}")
    for label in data_sizes.keys():
        res = all_results[label]
        print(f"{label:<12} "
              f"{format_seconds(res['seq_sort']):<12} {format_seconds(res['seq_filter']):<12} "
              f"{format_seconds(res['thread_sort']):<12} {format_seconds(res['thread_filter']):<12} "
              f"{format_seconds(res['mp_sort']):<12} {format_seconds(res['mp_filter'])}")
