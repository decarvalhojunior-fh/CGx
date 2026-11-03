defmodule CGxTest13 do
  use ExUnit.Case
  doctest CGx

  @tag timeout: :infinity

  test "NPB Like COO matrix - NO DEFN" do

    tol = 0.0
    class = :W

    {z, rnorm, zeta} = CGxExamples.npb_like_coo_matrix_cpu_1(tol, class)

    IO.inspect(z, label: "z")
    IO.inspect(rnorm, label: "solution residual")
    IO.inspect(zeta, label: "zeta")

    assert rnorm <= tol

  end

end
