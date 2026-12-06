library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ${layer_name} is
    port (
        clock, enable : in std_logic;
        x : in std_logic_vector(${data_width}-1 downto 0);
        y : out std_logic_vector(${data_width}-1 downto 0)
    );
end entity;

architecture rtl of ${layer_name} is
    constant minimum : signed(${data_width}-1 downto 0) := to_signed(${min_val}, ${data_width});
    constant maximum : signed(${data_width}-1 downto 0) := to_signed(${max_val}, ${data_width});
begin
    y <= (others => '0') when enable = '0' else
         std_logic_vector(minimum) when signed(x) < minimum else
         std_logic_vector(maximum) when signed(x) > maximum else
         x;
end architecture;
