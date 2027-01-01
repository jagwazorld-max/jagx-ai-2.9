CXX := g++
CXXFLAGS := -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -Wno-unused-result
TARGET := jagx_engine

all: $(TARGET)

$(TARGET): jagx_train.cpp
	$(CXX) $(CXXFLAGS) -o $(TARGET) jagx_train.cpp -lm

clean:
	rm -f $(TARGET)
