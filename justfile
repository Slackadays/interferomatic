default:
  @just --list

gage_inc := "/home/gage/gage-linux-driver/Include/Public"
shim := "src/libgage_acq.so"
csv_shim := "src/libbulk_csv.so"

build:
  gcc -O2 -fPIC -shared \
    -I{{gage_inc}} \
    src/gage_acq.c \
    -o {{shim}} \
    -lCsSsm -lpthread \
    -Wl,-rpath,/usr/local/lib
  g++ -O2 -std=c++17 -fPIC -shared -pthread \
    src/bulk_csv.cc \
    -o {{csv_shim}}

clean:
  rm -f {{shim}} {{csv_shim}} src/*.o

run: build
  python3 main.py