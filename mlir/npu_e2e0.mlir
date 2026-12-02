module {
  func.func @main_graph() {
    %0 = mydialect.constant_tensor dense<10> : tensor<i32> : <[], i32>
    %1 = mydialect.tensor_to_scalar %0 : !mydialect.tensor<[], i32>, i32
    %2 = mydialect.hw_mul %1, %1 : i32
    %3 = mydialect.scalar_to_tensor %2 : i32, !mydialect.tensor<[], i32>
    %4 = mydialect.add_tensor %3, %3 : !mydialect.tensor<[], i32>
    mydialect.print %4 : !mydialect.tensor<[], i32>
    return
  }
}
