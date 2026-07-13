
# 生成报告
nsys profile --stats=true ./matrixMul.exe

# 查看完整统计
nsys stats report*.nsys-rep


# 生成 ncu 报告
ncu --page details -f -o matrixMul ./matrixMul.exe



