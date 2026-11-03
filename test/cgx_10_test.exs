defmodule CGxTest10 do
  use ExUnit.Case
  doctest CGx

  @tag timeout: :infinity

  test "NPB Like CSR1 matrix" do

    tol = 0.0

    class = :S
    {z, rnorm, zeta} = CGxExamples.npb_like_csr1_matrix(tol, class)

    IO.inspect(z, label: "z")
    IO.inspect(rnorm, label: "solution residual")
    IO.inspect(zeta, label: "zeta")


    assert rnorm <= tol

  end

end
