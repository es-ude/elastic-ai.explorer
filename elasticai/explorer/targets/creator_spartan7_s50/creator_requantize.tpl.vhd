library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ${layer_name} is
    port (
        clock, enable : in std_logic;
        x : in std_logic_vector(${input_bits}-1 downto 0);
        y : out std_logic_vector(${output_bits}-1 downto 0)
    );
end entity;

architecture rtl of ${layer_name} is
begin
    process(all)
        variable raw : integer;
    begin
        -- Integer division truncates toward zero on both signs.
        raw := (to_integer(signed(x)) * ${numerator}) / ${denominator};
        if raw < ${minimum} then
            raw := ${minimum};
        elsif raw > ${maximum} then
            raw := ${maximum};
        end if;
        y <= std_logic_vector(to_signed(raw, y'length));
    end process;
end rtl;
