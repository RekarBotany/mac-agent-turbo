#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <unistd.h>
int main(int argc, char **argv) { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice();
  int hold = argc > 1 ? atoi(argv[1]) : 1;
  NSMutableArray *keep = [NSMutableArray array];
  int ok = 0;
  for (int i = 0; i < hold; i++) { id<MTLSharedEvent> e = [d newSharedEvent]; if (e) { ok++; [keep addObject:e]; } }
  printf("pid %d: held %d/%d shared events\n", getpid(), ok, hold); fflush(stdout);
  sleep(argc > 2 ? atoi(argv[2]) : 0);
}}
