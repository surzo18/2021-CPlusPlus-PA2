# Parallel algorithms with CUDA

**Coursework archive · 2021** · Four university labs exploring how data moves between CPU and GPU memory.

## From two vectors to one result

In the first exercise each thread computes one element of the sum. For example, adding `[1, 2, 3]` to `[4, 5, 6]` gives `[5, 7, 9]`.

```mermaid
flowchart LR
  A[Host vectors A and B] -->|Copy| B[Device memory]
  B --> C[CUDA kernel]
  C --> D[Result vector C]
  D -->|Copy back| E[Host result]
```

## Lab guide

| Lab | Focus | Files |
|---|---|---|
| 02 | Vector addition and host/device allocation | [Assignment](Practical%20Lesson%2002/tasks.md) · [Runner](Practical%20Lesson%2002/Runner.cu) |
| 03 | Page-locked host memory and pitched matrices | [Assignment](Practical%20Lesson%2003/tasks.md) · [Runner](Practical%20Lesson%2003/Runner.cu) |
| 04 | Shared memory and a rain particle simulation | [Assignment](Practical%20Lesson%2004/tasks.md) · [Runner](Practical%20Lesson%2004/Runner.cu) |
| 05 | Constant memory for scalars, structures and arrays | [Assignment](Practical%20Lesson%2005/tasks.md) · [Project](Practical%20Lesson%2005/) |

The lab folders contain CUDA 11.2 / Visual Studio 2019 templates. Running kernels requires a compatible NVIDIA GPU and CUDA toolchain. Some original course links require institutional access.

## Author and license

[Adrián Mindek](https://github.com/surzo18) · Free for non-commercial use only.
