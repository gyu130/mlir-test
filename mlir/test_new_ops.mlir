module {
  func.func @sigmoid(%x: !mydialect.tensor<[2,3], f32>) -> !mydialect.tensor<[2,3], f32> {
    %sg = mydialect.sigmoid_tensor %x : <[2,3], f32>
    return %sg : !mydialect.tensor<[2,3], f32>
  }

  func.func @tanh(%x: !mydialect.tensor<[2,3], f32>) -> !mydialect.tensor<[2,3], f32> {
    %th = mydialect.tanh_tensor %x : <[2,3], f32>
    return %th : !mydialect.tensor<[2,3], f32>
  }

  // MaxPool2d stride=2, 4->2
  func.func @maxpool(%img: !mydialect.tensor<[1,1,4,4], f32>) -> !mydialect.tensor<[1,1,2,2], f32> {
    %mp = mydialect.maxpool2d_tensor %img {kernel_shape = [2, 2], strides = [2, 2]}
      : <[1,1,4,4], f32> -> <[1,1,2,2], f32>
    return %mp : !mydialect.tensor<[1,1,2,2], f32>
  }

  // AvgPool2d stride=1 (default), 4->3
  func.func @avgpool(%img: !mydialect.tensor<[1,1,4,4], f32>) -> !mydialect.tensor<[1,1,3,3], f32> {
    %ap = mydialect.avgpool2d_tensor %img {kernel_shape = [2, 2]}
      : <[1,1,4,4], f32> -> <[1,1,3,3], f32>
    return %ap : !mydialect.tensor<[1,1,3,3], f32>
  }

  // BatchNorm
  func.func @batchnorm(%img: !mydialect.tensor<[2,3,4,4], f32>,
                       %g: !mydialect.tensor<[3], f32>,
                       %b: !mydialect.tensor<[3], f32>,
                       %m: !mydialect.tensor<[3], f32>,
                       %v: !mydialect.tensor<[3], f32>)
      -> !mydialect.tensor<[2,3,4,4], f32> {
    %bn = mydialect.batch_norm_tensor %img, %g, %b, %m, %v
      {epsilon = 1.000000e-05 : f32}
      : <[2,3,4,4], f32>, <[3], f32>, <[3], f32>, <[3], f32>, <[3], f32> -> <[2,3,4,4], f32>
    return %bn : !mydialect.tensor<[2,3,4,4], f32>
  }
}
